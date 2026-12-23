"""Task 6, part A: build the inference bundle, check it against the research model, register it.

    python scripts/package_model.py                  # build, verify, register locally
    python scripts/package_model.py --register-only  # register an existing bundle (docker compose)
    python scripts/package_model.py --smoke          # random tiny model, to test the image in CI
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mlflow
import numpy as np
import pandas as pd
import torch

from src.common.config import load_config
from src.serving import registry

BUNDLE = ROOT / "models" / "serving_bundle"


def build(config: dict, checkpoint: Path | None = None, out_bundle: Path = BUNDLE, report_name: str | None = "packaging") -> dict:
    """Bundle a fine-tuned gated fusion and verify it reproduces the research code on the test set."""
    from transformers import AutoModel, AutoTokenizer

    from src.evaluation import common, stats
    from src.monitoring import drift
    from src.serving import bundle
    from src.serving.predictor import Predictor
    from src.training import runner

    name = config["model"]["encoders"]["text"]["name"]
    pretrained = AutoModel.from_pretrained(name, attn_implementation="eager").eval()
    tokenizer = AutoTokenizer.from_pretrained(name)
    checkpoint = checkpoint or ROOT / config["task5"]["finetuned_dir"] / f"{common.FINAL}.pt"
    head, block, settings = common.load_finetuned(config, checkpoint, pretrained.transformer.layer[-1])
    backbone = copy.deepcopy(pretrained)
    backbone.transformer.layer[-1] = block
    records, labels, scaling = common.records_for(config)

    onet_dir = ROOT / config["paths"]["interim"]["onet_dir"]
    tables = {table: pd.read_csv(onet_dir / f"{table}.csv", encoding="utf-8-sig") for table in bundle.ONET_FILES}
    info = {"max_length": config["task5"]["finetune"]["max_length"], "smoke": False,
            "trained_at": datetime.fromtimestamp(checkpoint.stat().st_mtime, UTC).date().isoformat(),
            **runner.data_version(config)}
    shutil.rmtree(out_bundle, ignore_errors=True)
    bundle.write(out_bundle, model=head, backbone=backbone, tokenizer=tokenizer, settings=settings, labels=labels,
                 scaling=scaling, onet=tables, info=info)
    predictor = Predictor(out_bundle)

    outputs, gaps, feature_gap = {}, [], 0.0
    for split in ("validation", "test"):
        texts = common.texts_of(config, split)
        rows = []
        for text, record in zip(texts, records[split]):
            features = predictor.derive_features(text)
            feature_gap = max(feature_gap, float((predictor.scale(features) - record["tabular"]).abs().max()))
            with torch.no_grad():
                # Research path: frozen blocks, then the fine-tuned block, then the head.
                batch = tokenizer(text, truncation=True, max_length=info["max_length"], return_tensors="pt")
                hidden = pretrained(**batch, output_hidden_states=True).hidden_states[-2]
                pooled = block(hidden, attn_mask=batch["attention_mask"])[-1][0].mean(dim=0)
                # An empty CV has no modality at all, exactly as in training.
                masks = {m: torch.tensor([record[f"has_{m}"]]) for m in head.modalities}
                expected = head({"text": pooled[None], "tabular": record["tabular"][None]},
                                masks)[0].softmax(dim=-1).numpy()
            served = predictor.probabilities(text, features, record["has_text"], record["has_tabular"])
            gaps.append(float(np.abs(served - expected).max()))
            rows.append({"features": [features[n] for n in predictor.feature_names],
                         "embedding": predictor.embed(text).numpy(), "probability": served,
                         "text": text, "label": record["label"]})
        outputs[split] = rows
        print(f"{split}: {len(rows)} CVs checked", flush=True)

    truth = np.array([r["label"] for r in outputs["test"]])
    guess = np.array([r["probability"].argmax() for r in outputs["test"]])
    check = {"examples": len(gaps), "max_probability_gap": max(gaps), "max_scaled_feature_gap": feature_gap,
             "test_macro_f1": stats.macro_f1(truth, guess, len(labels)), "test_accuracy": float((truth == guess).mean()),
             "validation_macro_f1": stats.macro_f1(
                 np.array([r["label"] for r in outputs["validation"]]),
                 np.array([r["probability"].argmax() for r in outputs["validation"]]), len(labels))}
    if check["max_probability_gap"] > 1e-4 or feature_gap > 1e-4:
        raise SystemExit(f"Non-regression test failed: {check}")

    train_texts = common.texts_of(config, "train")
    validation = outputs["validation"]
    reference = drift.build_reference(
        features=[[f[n] for n in predictor.feature_names]
                  for f in (predictor.derive_features(t) for t in train_texts)],
        feature_names=predictor.feature_names, embeddings=np.stack([r["embedding"] for r in validation]),
        predictions=[int(r["probability"].argmax()) for r in validation],
        confidences=[float(r["probability"].max()) for r in validation], texts=train_texts, n_labels=len(labels))
    pool = [{"features": r["features"], "projection": drift.project(reference, r["embedding"]).tolist(),
             "prediction": int(r["probability"].argmax()), "confidence": float(r["probability"].max()),
             "missing_text": False, "missing_tabular": False,
             "unseen_rate": drift.unseen_rate(reference, r["text"]), "label": None} for r in outputs["test"]]
    reference.pop("_known", None)
    window = config["task6"]["monitoring"]["window"]
    reference["thresholds"] = drift.calibrate(reference, pool, window)
    torch.save({k: torch.from_numpy(v) if isinstance(v, np.ndarray) else v for k, v in reference.items()},
               out_bundle / "reference.pt")

    manifest = json.loads((out_bundle / "manifest.json").read_text(encoding="utf-8"))
    manifest["metrics"] = {k: check[k] for k in ("validation_macro_f1", "test_macro_f1", "test_accuracy")}
    (out_bundle / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    report = {"non_regression": check, "thresholds": reference["thresholds"], "window": window}
    if report_name:
        out = ROOT / "reports" / "task6"
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{report_name}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


def _local_commit() -> str:
    from src.training.runner import (
        git_commit,  # training dependencies, absent from the service image
    )

    return git_commit(ROOT)


def register_bundle(folder: Path, alias: str = registry.ALIAS) -> int:
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    fingerprint = hashlib.sha256((folder / "head.pt").read_bytes() + (folder / "manifest.json").read_bytes()).hexdigest()[:16]
    try:
        current = mlflow.MlflowClient().get_model_version_by_alias(registry.MODEL_NAME, alias)
        if current.tags.get("bundle") == fingerprint:
            print(f"{registry.MODEL_NAME} version {current.version} is already @{alias}")
            return int(current.version)
    except mlflow.MlflowException:
        pass
    tags = {"bundle": fingerprint, "git_commit": os.environ.get("GIT_COMMIT") or _local_commit(),
            "data_hash": manifest.get("data_hash", "synthetic"),
            "trained_at": manifest["trained_at"], "smoke": str(manifest.get("smoke", False))}
    version = registry.register(folder, tags, manifest.get("metrics", {}), alias)
    print(f"registered {registry.MODEL_NAME} version {version} as @{alias}")
    return version


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/params.yaml")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--register-only", action="store_true")
    parser.add_argument("--no-register", action="store_true")
    parser.add_argument("--bundle", default=str(BUNDLE))
    args = parser.parse_args(argv)
    if "MLFLOW_TRACKING_URI" not in os.environ:
        mlflow.set_tracking_uri(load_config(args.config)["mlflow"]["tracking_uri"])
    folder = Path(args.bundle)
    if args.smoke:
        from tests.serving_fixtures import make_bundle

        folder = make_bundle(ROOT / "models" / "smoke_bundle")
    elif not args.register_only:
        build(load_config(args.config), out_bundle=folder)
    if not args.no_register:
        register_bundle(folder)


if __name__ == "__main__":
    main()
