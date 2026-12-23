"""Part F: latency, size, quantisation, explicit selection criteria and MLflow registry.

Performance and robustness are read on validation; latency and size are measured on this CPU.
"""

from __future__ import annotations

import argparse
import copy
import io
import pickle
import platform
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mlflow
import mlflow.pytorch
import mlflow.sklearn
import numpy as np
import pandas as pd
import torch
from transformers import AutoModel

from scripts.robustness import Encoder, tabular_scaler, truncate
from src.data import load_split
from src.evaluation import common, stats
from src.models.encoders.text_encoder import TextBackbone, tokenize_windows
from src.training import runner


def megabytes(model: torch.nn.Module) -> float:
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return buffer.getbuffer().nbytes / 2**20


def percentiles(function, items) -> dict[str, float]:
    function(items[0])  # warm-up
    times = []
    for item in items:
        started = time.perf_counter()
        function(item)
        times.append((time.perf_counter() - started) * 1000)
    return {"p50_ms": float(np.percentile(times, 50)), "p95_ms": float(np.percentile(times, 95))}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/params.yaml")
    parser.add_argument("--examples", type=int, default=60)
    args = parser.parse_args(argv)
    config = common.load_config(args.config)
    out = common.output_dir(config)
    records, labels, scaling = common.records_for(config)
    count = len(labels)
    truth = common.labels_of(records["validation"])
    texts = common.texts_of(config, "validation")
    frame = load_split(config, "validation")
    params = common.best_params(config)
    tfidf = common.fit_tfidf(config, params[common.TFIDF])
    encode = Encoder(config)
    truncated = [truncate(t, 0.5) for t in texts]
    half_text = encode("validation_keep_0.5", truncated)
    torch.manual_seed(0)
    random.seed(0)
    rng = np.random.default_rng(0)
    half = rng.random(len(truth)) < 0.5
    clean = torch.stack([r["tabular"] for r in records["validation"]])
    noisy = clean + torch.randn_like(clean)

    settings_text = config["model"]["encoders"]["text"]
    backbone = TextBackbone(settings_text["name"], settings_text["pooling"]).eval()
    tokenizer = TextBackbone.tokenizer(settings_text["name"])
    scale = tabular_scaler(config)
    sample = [frame.iloc[[i]] for i in range(args.examples)]

    def embed_one(row):
        tokens = tokenize_windows(tokenizer, row["Resume_str"].fillna("").tolist(), settings_text["max_length"],
                                  settings_text["max_windows"])
        with torch.no_grad():
            return backbone(tokens["input_ids"], tokens["attention_mask"])

    candidates = {}
    for variant in common.NEURAL:
        model, settings = common.load_model(config, variant)
        modalities = model.modalities

        def score(masks=None, values=None, model=model, settings=settings) -> float:
            output = common.logits(model, records["validation"], settings, masks, values)
            return stats.macro_f1(truth, output.argmax(axis=1), count)

        conditions = []
        if "text" in modalities:
            conditions += [score(masks={"text": half}), score(values={"text": half_text})]
        else:
            conditions += [score(), score()]
        if "tabular" in modalities:
            conditions += [score(masks={"tabular": half}), score(values={"tabular": noisy})]
        else:
            conditions += [score(), score()]

        def predict(row, model=model, modalities=modalities):
            inputs = {}
            if "text" in modalities:
                inputs["text"] = embed_one(row)
            if "tabular" in modalities:
                inputs["tabular"] = scale(row)
            with torch.no_grad():
                return model(inputs)

        size = megabytes(model) + (megabytes(backbone) if "text" in modalities else 0.0)
        candidates[variant] = {"validation_macro_f1": score(), "robustness_macro_f1": float(np.mean(conditions)),
                               "size_mb": size, **percentiles(predict, sample),
                               "parameters": sum(p.numel() for p in model.parameters())}
        print(variant, candidates[variant], flush=True)

    # Fine-tuned candidates: same pretrained DistilBERT with the retrained last block, one window.
    length = config["task5"]["finetune"]["max_length"]
    pretrained = AutoModel.from_pretrained(settings_text["name"], attn_implementation="eager").eval()
    finetuned = {}

    def encode_finetuned(items, encoder) -> torch.Tensor:
        outputs = []
        for start in range(0, len(items), 16):
            tokens = tokenizer(items[start:start + 16], truncation=True, max_length=length, padding=True,
                               return_tensors="pt")
            with torch.no_grad():
                hidden = encoder(**tokens).last_hidden_state
            weights = tokens["attention_mask"].unsqueeze(-1).float()
            outputs.append((hidden * weights).sum(dim=1) / weights.sum(dim=1))
        return torch.cat(outputs)

    for variant in ("unimodal-texte", common.FINAL):
        path = ROOT / config["task5"]["finetuned_dir"] / f"{variant}.pt"
        model, block, settings = common.load_finetuned(config, path, pretrained.transformer.layer[-1])
        encoder = copy.deepcopy(pretrained)
        encoder.transformer.layer[-1] = block
        name = f"{variant}-affine"
        finetuned[name] = torch.nn.ModuleDict({"encoder": encoder, "head": model})
        full = encode_finetuned(texts, encoder)

        def score(masks=None, values=None, model=model, settings=settings, full=full) -> float:
            output = common.logits(model, records["validation"], settings, masks, {"text": full, **(values or {})})
            return stats.macro_f1(truth, output.argmax(axis=1), count)

        conditions = [score(masks={"text": half}), score(values={"text": encode_finetuned(truncated, encoder)})]
        if "tabular" in model.modalities:
            conditions += [score(masks={"tabular": half}), score(values={"tabular": noisy})]
        else:
            conditions += [score(), score()]

        def predict(row, model=model, encoder=encoder):
            inputs = {"text": encode_finetuned(row["Resume_str"].fillna("").tolist(), encoder)}
            if "tabular" in model.modalities:
                inputs["tabular"] = scale(row)
            with torch.no_grad():
                return model(inputs)

        candidates[name] = {"validation_macro_f1": score(), "robustness_macro_f1": float(np.mean(conditions)),
                            "size_mb": megabytes(encoder) + megabytes(model), **percentiles(predict, sample),
                            "parameters": sum(p.numel() for p in model.parameters())
                            + sum(p.numel() for p in block.parameters())}
        print(name, candidates[name], flush=True)

    def tfidf_score(items) -> float:
        return stats.macro_f1(truth, tfidf.predict(items), count)

    conditions = [tfidf_score(["" if hide else t for t, hide in zip(texts, half)]), tfidf_score(truncated),
                  tfidf_score(texts), tfidf_score(texts)]
    candidates[common.TFIDF] = {
        "validation_macro_f1": tfidf_score(texts), "robustness_macro_f1": float(np.mean(conditions)),
        "size_mb": len(pickle.dumps(tfidf)) / 2**20,
        **percentiles(lambda row: tfidf.predict_proba(row["Resume_str"].fillna("")), sample),
        "parameters": int(tfidf[-1].coef_.size + tfidf[-1].intercept_.size)}

    weights = config["task5"]["selection"]["weights"]
    best = {key: max(c[key] for c in candidates.values()) for key in ("validation_macro_f1", "robustness_macro_f1")}
    least = {key: min(c[key] for c in candidates.values()) for key in ("p95_ms", "size_mb")}
    for entry in candidates.values():
        entry["score"] = (weights["performance"] * entry["validation_macro_f1"] / best["validation_macro_f1"]
                          + weights["robustness"] * entry["robustness_macro_f1"] / best["robustness_macro_f1"]
                          + weights["latency"] * least["p95_ms"] / entry["p95_ms"]
                          + weights["size"] * least["size_mb"] / entry["size_mb"])
    selected = max(candidates, key=lambda name: candidates[name]["score"])

    # Compression bonus: dynamic int8 quantisation of the encoder, measured on the retained fusion.
    quantised = torch.quantization.quantize_dynamic(
        TextBackbone(settings_text["name"], settings_text["pooling"]).eval(), {torch.nn.Linear}, dtype=torch.qint8)
    model, settings = common.load_model(config, common.FINAL)
    from src.features import embed

    test_texts = common.texts_of(config, "test")
    test_truth = common.labels_of(records["test"])
    compression = {}
    for name, encoder in (("float32", backbone), ("int8 dynamique", quantised)):
        values = embed(test_texts, encoder, tokenizer, settings_text, 16, torch.device("cpu"))
        output = common.logits(model, records["test"], settings, values={"text": values})

        def one(row, encoder=encoder):
            tokens = tokenize_windows(tokenizer, row["Resume_str"].fillna("").tolist(), settings_text["max_length"],
                                      settings_text["max_windows"])
            with torch.no_grad():
                return encoder(tokens["input_ids"], tokens["attention_mask"])

        compression[name] = {"test_macro_f1": stats.macro_f1(test_truth, output.argmax(axis=1), count),
                             "encoder_size_mb": megabytes(encoder), **percentiles(one, sample)}
        print(name, compression[name], flush=True)

    report = {"weights": weights, "candidates": candidates, "selected": selected, "compression": compression,
              "hardware": {"processor": platform.processor(), "threads": torch.get_num_threads(), "gpu": False}}

    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    mlflow.set_experiment("task5_selection")
    with mlflow.start_run(run_name=f"final-{selected}"):
        mlflow.set_tags({"model_type": selected, "task": "task5", "author": config["mlflow"]["author"],
                         **runner.data_version(config)})
        mlflow.log_params({f"best.{key}": value
                           for key, value in params[selected.removesuffix('-affine')].items()})
        mlflow.log_metrics({key: float(value) for key, value in candidates[selected].items()})
        common.write_json(out / "labels.json", labels)
        mlflow.log_artifact(str(out / "labels.json"))
        registered = "cv-category-classifier"
        if selected == common.TFIDF:
            mlflow.sklearn.log_model(tfidf, "model", registered_model_name=registered)
        else:
            chosen = finetuned[selected] if selected in finetuned else common.load_model(config, selected)[0]
            mlflow.pytorch.log_model(chosen, "model", registered_model_name=registered)
            path = out / "scaling.pt"
            torch.save(scaling, path)
            mlflow.log_artifact(str(path))
            path.unlink()
    versions = mlflow.MlflowClient().search_model_versions(f"name='{registered}'")
    report["registry"] = {"name": registered, "version": max(int(v.version) for v in versions)}
    common.write_json(out / "selection.json", report)
    pd.DataFrame(candidates).T.to_csv(out / "selection.csv")
    print("selected", selected, flush=True)


if __name__ == "__main__":
    main()
