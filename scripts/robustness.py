"""Part D: missing modalities, noise, mismatched modalities and distribution shift on the test set."""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from scripts.run_baselines import mask_category_words
from src.data import load_split
from src.data.tabular_features import ONetMatcher, _onet_extra_text, build_feature_table
from src.evaluation import common, stats
from src.models.encoders.text_encoder import TextBackbone
from src.training import runner

MODELS = (common.FINAL, "fusion-simple-concat", "fusion-simple-late", "unimodal-texte", "unimodal-tabulaire")


def typos(text: str, rate: float, rng: random.Random) -> str:
    """Replace, drop or swap letters with probability ``rate``."""
    letters = list(text)
    position = 0
    while position < len(letters):
        if letters[position].isalpha() and rng.random() < rate:
            kind = rng.choice(("replace", "drop", "swap"))
            if kind == "replace":
                letters[position] = rng.choice("abcdefghijklmnopqrstuvwxyz")
            elif kind == "drop":
                letters[position] = ""
            elif position + 1 < len(letters):
                letters[position], letters[position + 1] = letters[position + 1], letters[position]
                position += 1
        position += 1
    return "".join(letters)


def truncate(text: str, kept: float) -> str:
    words = text.split()
    return " ".join(words[: max(1, int(len(words) * kept))]) if words else text


class Encoder:
    """Frozen DistilBERT, cached on disk per corrupted version of a split."""

    def __init__(self, config):
        self.config = config
        self.settings = config["model"]["encoders"]["text"]
        self.backbone = self.tokenizer = None

    def __call__(self, name: str, texts: list[str]) -> torch.Tensor:
        from src.features import embed

        folder = ROOT / self.config["task5"]["cache_dir"]
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{name}.pt"
        if path.is_file():
            return torch.load(path, weights_only=True)
        if self.backbone is None:
            self.backbone = TextBackbone(self.settings["name"], self.settings["pooling"]).eval()
            self.tokenizer = TextBackbone.tokenizer(self.settings["name"])
        values = embed(texts, self.backbone, self.tokenizer, self.settings, 16, torch.device("cpu"))
        torch.save(values, path)
        print(f"embedded {name}", flush=True)
        return values


def tabular_scaler(config):
    """Numeric features of arbitrary texts, standardised with the training statistics."""
    import pandas as pd

    onet = ROOT / config["paths"]["interim"]["onet_dir"]
    matcher = ONetMatcher().fit(pd.read_csv(onet / "occupations.csv", encoding="utf-8-sig"), _onet_extra_text(onet))

    def table(frame):
        built = build_feature_table(frame, matcher).drop(columns=["ID", "has_tabular"])
        return torch.tensor(built.to_numpy(dtype="float32"))

    train = table(load_split(config, "train"))
    mean, std = train.mean(dim=0), train.std(dim=0).clamp(min=1e-6)
    return lambda frame: (table(frame) - mean) / std


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/params.yaml")
    args = parser.parse_args(argv)
    config = common.load_config(args.config)
    out = common.output_dir(config)
    grid = config["task5"]["robustness"]
    torch.manual_seed(42)
    records, labels, _ = common.records_for(config)
    test = records["test"]
    truth, count, size = common.labels_of(test), len(labels), len(test)
    models = {name: common.load_model(config, name) for name in MODELS}
    tfidf = common.fit_tfidf(config, common.best_params(config)[common.TFIDF])
    texts = common.texts_of(config, "test")
    frame = load_split(config, "test")

    def score(name, masks=None, values=None) -> float:
        model, settings = models[name]
        output = common.logits(model, test, settings, masks, values)
        return stats.macro_f1(truth, output.argmax(axis=1), count)

    def tfidf_score(corrupted) -> float:
        return stats.macro_f1(truth, tfidf.predict(corrupted), count)

    report: dict = {"missing": {}, "text_typos": {}, "text_truncation": {}, "tabular_noise": {},
                    "tabular_outliers": {}}

    # 1. Missing modality at inference, averaged over random draws of the affected examples.
    rng = np.random.default_rng(42)
    for modality in ("text", "tabular"):
        for rate in grid["missing_rates"]:
            draws = []
            for _ in range(grid["mask_draws"]):
                present = np.ones(size, dtype=bool)
                present[rng.permutation(size)[: round(rate * size)]] = False
                row = {name: score(name, masks={modality: present}) for name in MODELS
                       if modality in models[name][0].modalities}
                if modality == "text":
                    row[common.TFIDF] = tfidf_score([t if keep else "" for t, keep in zip(texts, present)])
                draws.append(row)
            report["missing"][f"{modality}@{rate}"] = {k: float(np.mean([d[k] for d in draws])) for k in draws[0]}

    # 2. Text corruptions: the text branch sees the corrupted text, the numeric branch the original.
    encode = Encoder(config)
    for key, levels, corrupt in (("text_typos", grid["typo_rates"], "typo"),
                                 ("text_truncation", grid["kept_text"], "keep")):
        for level in levels:
            changed = (corrupt == "typo" and level > 0) or (corrupt == "keep" and level < 1)
            generator = random.Random(42)
            altered = ([typos(t, level, generator) for t in texts] if corrupt == "typo"
                       else [truncate(t, level) for t in texts])
            values = {"text": encode(f"test_{corrupt}_{level}", altered)} if changed else None
            row = {name: score(name, values=values) for name in MODELS if "text" in models[name][0].modalities}
            row[common.TFIDF] = tfidf_score(altered if changed else texts)
            report[key][str(level)] = row

    clean = torch.stack([r["tabular"] for r in test])
    tabular_models = [n for n in MODELS if "tabular" in models[n][0].modalities]
    for level in grid["tabular_noise"]:
        noisy = clean + level * torch.randn_like(clean)
        report["tabular_noise"][str(level)] = {n: score(n, values={"tabular": noisy}) for n in tabular_models}
    for level in grid["outlier_rates"]:
        hit = torch.rand_like(clean) < level
        noisy = torch.where(hit, torch.sign(torch.randn_like(clean)) * 10.0, clean)
        report["tabular_outliers"][str(level)] = {n: score(n, values={"tabular": noisy}) for n in tabular_models}

    # 3. Mismatched modalities: the numeric features come from a CV of another category.
    donors = rng.permutation(size)
    for _ in range(100):
        same = np.flatnonzero(truth[donors] == truth)
        if not len(same):
            break
        for i in same:
            j = rng.integers(size)
            donors[i], donors[j] = donors[j], donors[i]
    valid = truth[donors] != truth
    mismatch = {"examples": int(valid.sum())}
    for name in (common.FINAL, "fusion-simple-concat", "fusion-simple-late"):
        model, settings = models[name]
        probabilities = common.softmax(common.logits(model, test, settings, values={"tabular": clean[donors]}))
        original = common.softmax(common.logits(model, test, settings))
        predicted = probabilities.argmax(axis=1)[valid]
        mismatch[name] = {
            "follows_text_label": float((predicted == truth[valid]).mean()),
            "follows_tabular_label": float((predicted == truth[donors][valid]).mean()),
            "neither": float(((predicted != truth[valid]) & (predicted != truth[donors][valid])).mean()),
            "mean_confidence_matched": float(original.max(axis=1)[valid].mean()),
            "mean_confidence_mismatched": float(probabilities.max(axis=1)[valid].mean()),
        }
    report["mismatch"] = mismatch

    # 4. Shift: job title words removed from the CV (both branches recomputed), and length subgroups.
    masked = mask_category_words(frame)
    to_table = tabular_scaler(config)
    values = {"text": encode("test_no_title", masked),
              "tabular": to_table(frame.assign(Resume_str=masked))}
    shift = {name: {"original": score(name), "title_words_removed": score(name, values=values)} for name in MODELS}
    shift[common.TFIDF] = {"original": tfidf_score(texts), "title_words_removed": tfidf_score(masked)}
    report["shift_title_words"] = shift
    words = np.array([len(t.split()) for t in texts])
    model, settings = models[common.FINAL]
    predicted = common.logits(model, test, settings).argmax(axis=1)
    groups = {"courts (< mediane)": words < np.median(words), "longs (>= mediane)": words >= np.median(words)}
    report["length_subgroups"] = {
        name: {"n": int(index.sum()), common.FINAL: stats.macro_f1(truth[index], predicted[index], count),
               common.TFIDF: stats.macro_f1(truth[index], tfidf.predict([t for t, k in zip(texts, index) if k]), count)}
        for name, index in groups.items()}

    common.write_json(out / "robustness.json", report)
    plot(out, report)
    runner.start_mlflow(config, "robustness", "task5-robustness", 42)
    import mlflow

    with mlflow.active_run():
        mlflow.log_artifact(str(out / "robustness.json"))
        mlflow.log_artifact(str(out / "robustness.png"))


def plot(out: Path, report: dict) -> None:
    panels = [("missing", "text", "taux de texte absent"), ("missing", "tabular", "taux de structurée absente"),
              ("text_typos", None, "taux de fautes de frappe"), ("text_truncation", None, "part du texte conservée"),
              ("tabular_noise", None, "écart type du bruit"), ("tabular_outliers", None, "taux de valeurs aberrantes")]
    figure, axes = plt.subplots(3, 2, figsize=(10, 10))
    for axis, (key, modality, label) in zip(axes.flat, panels):
        data = report[key]
        if modality:
            data = {name.split("@")[1]: row for name, row in data.items() if name.startswith(modality + "@")}
        levels = [float(level) for level in data]
        for name in next(iter(data.values())):
            axis.plot(levels, [row[name] for row in data.values()], marker="o", markersize=3, label=name)
        axis.set(xlabel=label, ylabel="macro-F1 test")
        if key == "text_truncation":
            axis.invert_xaxis()
    handles, names = axes.flat[0].get_legend_handles_labels()
    extra = axes.flat[1].get_legend_handles_labels()
    for handle, name in zip(*extra):
        if name not in names:
            handles.append(handle)
            names.append(name)
    figure.legend(handles, names, loc="upper center", ncol=3, fontsize=8)
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    figure.savefig(out / "robustness.png", dpi=130)
    plt.close(figure)


if __name__ == "__main__":
    main()
