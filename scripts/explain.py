"""Part E: modality contributions, interactions, attributions and tests of the explanations."""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import spearmanr

from src.data import load_split
from src.evaluation import common, stats
from src.models.encoders.text_encoder import TextBackbone, tokenize_windows
from src.training.engine import set_seed

FRACTIONS = (0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 1.0)


def modality_contributions(model, settings, records, labels) -> tuple[dict, np.ndarray]:
    """Exact Shapley values from the four combinations of present and absent modalities."""
    size, count = len(records), len(labels)
    truth = common.labels_of(records)
    absent, present = np.zeros(size, dtype=bool), np.ones(size, dtype=bool)
    outputs = {(t, s): common.softmax(common.logits(model, records, settings,
                                                    {"text": present if t else absent,
                                                     "tabular": present if s else absent}))
               for t in (False, True) for s in (False, True)}
    predicted = outputs[True, True].argmax(axis=1)
    rows = np.arange(size)
    value = {key: output[rows, predicted] for key, output in outputs.items()}
    text, table = stats.shapley_two(value[False, False], value[True, False], value[False, True], value[True, True])
    score = {key: stats.macro_f1(truth, output.argmax(axis=1), count) for key, output in outputs.items()}
    global_values = stats.shapley_two(score[False, False], score[True, False], score[False, True], score[True, True])
    report = {
        "macro_f1_by_coalition": {"aucune": score[False, False], "texte": score[True, False],
                                  "structuree": score[False, True], "les deux": score[True, True]},
        "shapley_macro_f1": {"texte": float(global_values[0]), "structuree": float(global_values[1])},
        "shapley_probability_mean": {"texte": float(text.mean()), "structuree": float(table.mean())},
        "share_of_examples_dominated_by_text": float((text > table).mean()),
        "by_class": {name: {"texte": float(text[truth == i].mean()), "structuree": float(table[truth == i].mean())}
                     for i, name in enumerate(labels)},
        "by_outcome": {key: {"texte": float(text[index].mean()), "structuree": float(table[index].mean())}
                       for key, index in (("correct", predicted == truth), ("erreur", predicted != truth))},
    }
    return report, np.stack([text, table], axis=1)


@torch.no_grad()
def emap(model, records, count) -> dict:
    """Compare the model with its additive projection: what do cross-modal interactions add?"""
    truth = common.labels_of(records)
    z_text = model.encoders["text"](torch.stack([r["text"][0] for r in records]))
    z_table = model.encoders["tabular"](torch.stack([r["tabular"] for r in records]))
    size = len(records)
    outputs = np.zeros((size, size, count), dtype="float32")
    for i in range(size):
        pair = {"text": z_text[i].expand(size, -1), "tabular": z_table}
        masks = {name: torch.ones(size, dtype=torch.bool) for name in pair}
        outputs[i] = model.head(model.fusion(pair, masks)).numpy()
    full = outputs[np.arange(size), np.arange(size)]
    additive = stats.emap_projection(outputs)
    return {"macro_f1_model": stats.macro_f1(truth, full.argmax(axis=1), count),
            "macro_f1_additive": stats.macro_f1(truth, additive.argmax(axis=1), count),
            "prediction_agreement": float((full.argmax(axis=1) == additive.argmax(axis=1)).mean())}


def tabular_importance(model, settings, records, names, count, repeats) -> dict:
    truth = common.labels_of(records)
    table = torch.stack([r["tabular"] for r in records])
    base = stats.macro_f1(truth, common.logits(model, records, settings).argmax(axis=1), count)
    rng = np.random.default_rng(0)
    drops = {}
    for column, name in enumerate(names):
        values = []
        for _ in range(repeats):
            shuffled = table.clone()
            shuffled[:, column] = table[rng.permutation(len(table)), column]
            output = common.logits(model, records, settings, values={"tabular": shuffled})
            values.append(base - stats.macro_f1(truth, output.argmax(axis=1), count))
        drops[name] = float(np.mean(values))
    return dict(sorted(drops.items(), key=lambda item: -item[1]))


class Explainer:
    """Forward pass from token embeddings, so gradients reach the words of the CV."""

    def __init__(self, model, config):
        settings = config["model"]["encoders"]["text"]
        self.backbone = TextBackbone(settings["name"], settings["pooling"]).eval()
        self.tokenizer = TextBackbone.tokenizer(settings["name"])
        self.settings = settings
        self.model = model

    def tokens(self, text):
        batch = tokenize_windows(self.tokenizer, [text], self.settings["max_length"], self.settings["max_windows"])
        return batch["input_ids"][0], batch["attention_mask"][0]

    def words(self, ids, attention):
        """Groups of token positions forming words; special and padding tokens are excluded."""
        special = set(self.tokenizer.all_special_ids)
        groups, strings = [], []
        for window in range(ids.shape[0]):
            for position in range(ids.shape[1]):
                token = int(ids[window, position])
                if not attention[window, position] or token in special:
                    continue
                piece = self.tokenizer.convert_ids_to_tokens(token)
                if piece.startswith("##") and groups:
                    groups[-1].append((window, position))
                    strings[-1] += piece[2:]
                else:
                    groups.append([(window, position)])
                    strings.append(piece)
        return groups, strings

    def logits(self, embeddings, attention, table):
        hidden = self.backbone.encoder(inputs_embeds=embeddings, attention_mask=attention).last_hidden_state
        weights = attention.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * weights).sum(dim=(0, 1)) / weights.sum()
        masks = {name: torch.ones(1, dtype=torch.bool) for name in ("text", "tabular")}
        return self.model({"text": pooled[None], "tabular": table[None]}, masks)[0]

    def integrated_gradients(self, ids, attention, table, target, steps):
        lookup = self.backbone.encoder.embeddings.word_embeddings
        special = torch.tensor(self.tokenizer.all_special_ids)
        baseline_ids = torch.where(torch.isin(ids, special), ids, torch.tensor(self.tokenizer.mask_token_id))
        with torch.no_grad():
            start, end = lookup(baseline_ids), lookup(ids)
            difference = float(self.logits(end, attention, table)[target]
                               - self.logits(start, attention, table)[target])
        total = torch.zeros_like(end)
        for step in range(steps):
            point = (start + (step + 0.5) / steps * (end - start)).requires_grad_(True)
            gradient, = torch.autograd.grad(self.logits(point, attention, table)[target], point)
            total += gradient
        scores = ((end - start) * total / steps).sum(dim=-1)
        return scores, difference

    @torch.no_grad()
    def probability(self, ids, attention, table, target) -> float:
        lookup = self.backbone.encoder.embeddings.word_embeddings
        return float(self.logits(lookup(ids), attention, table).softmax(dim=-1)[target])

    def curve(self, ids, attention, table, target, groups, order, insertion: bool) -> list[float]:
        values = []
        for fraction in FRACTIONS:
            chosen = set(order[: round(fraction * len(order))].tolist())
            changed = ids.clone()
            for index, group in enumerate(groups):
                if (index in chosen) != insertion:
                    for window, position in group:
                        changed[window, position] = self.tokenizer.mask_token_id
            values.append(self.probability(changed, attention, table, target))
        return values


def area(curve) -> float:
    return float(np.trapezoid(curve, FRACTIONS))


def randomised(model, seed=0):
    set_seed(seed)
    clone = copy.deepcopy(model)
    for module in clone.modules():
        if hasattr(module, "reset_parameters"):
            module.reset_parameters()
    return clone.eval()


def tabular_attribution(model, text, table, target, steps=50):
    """Integrated gradients of the numeric features; the baseline is the training mean (zero)."""
    total = torch.zeros_like(table)
    masks = {name: torch.ones(1, dtype=torch.bool) for name in ("text", "tabular")}
    for step in range(steps):
        point = (table * (step + 0.5) / steps).requires_grad_(True)
        output = model({"text": text[None], "tabular": point[None]}, masks)[0, target]
        total += torch.autograd.grad(output, point)[0]
    return table * total / steps


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/params.yaml")
    args = parser.parse_args(argv)
    config = common.load_config(args.config)
    grid = config["task5"]["explain"]
    out = common.output_dir(config)
    set_seed(42)
    records, labels, _ = common.records_for(config)
    test, count = records["test"], len(labels)
    truth = common.labels_of(test)
    model, settings = common.load_model(config, common.FINAL)
    import pandas as pd

    names = pd.read_csv(ROOT / config["paths"]["processed"]["tabular_dir"] / "test.csv", nrows=1).drop(
        columns=["ID", "has_tabular"]).columns.tolist()
    texts = common.texts_of(config, "test")
    identifiers = load_split(config, "test")["ID"].astype(str).tolist()

    report, contributions = modality_contributions(model, settings, test, labels)
    report = {"shapley": report, "emap": {}}
    for variant in (common.FINAL, "fusion-simple-concat"):
        other, _ = common.load_model(config, variant)
        report["emap"][variant] = emap(other, test, count)
    report["tabular_permutation"] = tabular_importance(model, settings, test, names, count,
                                                       grid["permutation_repeats"])
    print("modality level done", flush=True)

    predicted = common.logits(model, test, settings).argmax(axis=1)
    rng = np.random.default_rng(42)
    right = rng.permutation(np.flatnonzero(predicted == truth))[: grid["examples"] // 2]
    wrong = rng.permutation(np.flatnonzero(predicted != truth))[: grid["examples"] // 2]
    chosen = [i for pair in zip(right, wrong) for i in pair]
    explainer = Explainer(model, config)
    broken = randomised(model)
    broken_all = Explainer(broken, config)
    broken_all.backbone = randomised(explainer.backbone, seed=1)
    text_curves = {key: [] for key in ("deletion", "deletion_random", "insertion", "insertion_random")}
    table_curves = {"deletion": [], "deletion_random": []}
    sanity = {"text_head_randomised": [], "text_all_randomised": [], "tabular_randomised": []}
    completeness, gallery = [], []

    for order_index, i in enumerate(chosen):
        ids, attention = explainer.tokens(texts[i])
        groups, words = explainer.words(ids, attention)
        table, target = test[i]["tabular"], int(predicted[i])
        scores, difference = explainer.integrated_gradients(ids, attention, table, target, grid["ig_steps"])
        by_word = np.array([sum(float(scores[w, p]) for w, p in group) for group in groups])
        completeness.append(abs(float(scores.sum()) - difference) / max(abs(difference), 1e-6))
        order = np.argsort(-by_word)
        shuffles = [rng.permutation(len(groups)) for _ in range(3)]
        for key, insertion in (("deletion", False), ("insertion", True)):
            text_curves[key].append(explainer.curve(ids, attention, table, target, groups, order, insertion))
            text_curves[f"{key}_random"].append(np.mean(
                [explainer.curve(ids, attention, table, target, groups, s, insertion) for s in shuffles], axis=0))

        attribution = tabular_attribution(model, test[i]["text"][0], table, target)
        ranked = torch.argsort(attribution, descending=True).numpy()

        def removed(sequence, i=i, table=table, target=target):
            values = []
            for fraction in FRACTIONS:
                changed = table.clone()
                changed[sequence[: round(fraction * len(sequence))].copy()] = 0.0
                output = common.logits(model, [test[i]], settings, values={"tabular": changed[None]})
                values.append(float(common.softmax(output)[0, target]))
            return values

        table_curves["deletion"].append(removed(ranked))
        table_curves["deletion_random"].append(np.mean([removed(rng.permutation(len(names))) for _ in range(5)],
                                                       axis=0))
        sanity["tabular_randomised"].append(float(spearmanr(
            attribution.detach().numpy(),
            tabular_attribution(broken, test[i]["text"][0], table, target).detach().numpy()).statistic))

        if order_index < grid["sanity_examples"]:
            for key, other in (("text_head_randomised", None), ("text_all_randomised", broken_all)):
                source = other or explainer
                if other is None:
                    original_model, explainer.model = explainer.model, broken
                changed, _ = source.integrated_gradients(ids, attention, table, target, grid["ig_steps"])
                if other is None:
                    explainer.model = original_model
                second = np.array([sum(float(changed[w, p]) for w, p in group) for group in groups])
                sanity[key].append(float(spearmanr(by_word, second).statistic))

        if order_index < 8:
            gallery.append({
                "id": identifiers[i], "true": labels[truth[i]], "predicted": labels[target],
                "correct": bool(truth[i] == target),
                "shapley_text": float(contributions[i, 0]), "shapley_tabular": float(contributions[i, 1]),
                "words_for": [words[j] for j in order if words[j].isalpha() and len(words[j]) > 2][:8],
                "words_against": [words[j] for j in order[::-1] if words[j].isalpha() and len(words[j]) > 2][:4],
                "features": [{"name": names[j], "attribution": float(attribution[j]),
                              "standardised_value": float(table[j])}
                             for j in torch.argsort(attribution.abs(), descending=True)[:4].tolist()],
            })
        print(f"explained {order_index + 1}/{len(chosen)}", flush=True)

    report["faithfulness"] = {
        "fractions": list(FRACTIONS),
        "text": {key: {"curve": np.mean(value, axis=0).tolist(), "area": area(np.mean(value, axis=0))}
                 for key, value in text_curves.items()},
        "tabular": {key: {"curve": np.mean(value, axis=0).tolist(), "area": area(np.mean(value, axis=0))}
                    for key, value in table_curves.items()},
        "integrated_gradients_completeness_error_median": float(np.median(completeness)),
        "examples": len(chosen),
    }
    report["sanity_spearman"] = {key: {"mean": float(np.mean(value)), "n": len(value)}
                                 for key, value in sanity.items()}
    report["gallery"] = gallery
    common.write_json(out / "explainability.json", report)
    plot(out, report, contributions, labels, truth)


def plot(out, report, contributions, labels, truth) -> None:
    figure, axis = plt.subplots(figsize=(10, 5))
    positions = np.arange(len(labels))
    for column, (name, offset) in enumerate((("texte", -0.2), ("structurée", 0.2))):
        axis.bar(positions + offset, [contributions[truth == i, column].mean() for i in positions], 0.4, label=name)
    axis.set_xticks(positions, labels, rotation=90, fontsize=7)
    axis.set_ylabel("valeur de Shapley (probabilité)")
    axis.legend()
    figure.tight_layout()
    figure.savefig(out / "shapley_by_class.png", dpi=130)
    plt.close(figure)

    faithfulness = report["faithfulness"]
    figure, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for axis, data, keys, title in (
            (axes[0], faithfulness["text"], ("deletion", "deletion_random"), "Texte : suppression"),
            (axes[1], faithfulness["text"], ("insertion", "insertion_random"), "Texte : insertion"),
            (axes[2], faithfulness["tabular"], ("deletion", "deletion_random"), "Structurée : suppression")):
        for key, label in zip(keys, ("ordre de l'attribution", "ordre aléatoire")):
            axis.plot(faithfulness["fractions"], data[key]["curve"], marker="o", markersize=3, label=label)
        axis.set(title=title, xlabel="part des éléments", ylabel="probabilité de la classe prédite")
        axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(out / "faithfulness.png", dpi=130)
    plt.close(figure)

    items = list(report["tabular_permutation"].items())[:12][::-1]
    figure, axis = plt.subplots(figsize=(7, 4))
    axis.barh([name for name, _ in items], [value for _, value in items])
    axis.set_xlabel("baisse de macro-F1 après permutation")
    figure.tight_layout()
    figure.savefig(out / "tabular_importance.png", dpi=130)
    plt.close(figure)


if __name__ == "__main__":
    main()
