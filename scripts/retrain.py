"""Task 6, part D.3: retraining loop with a champion / challenger comparison.

New labelled data (here simulated: training CVs rewritten with the new vocabulary) is added to
the training set, a challenger is trained like the champion, and both are compared on the clean
test set and on a drifted holdout that neither has seen. The challenger takes the ``champion``
alias only if it is not worse on clean data and clearly better on drifted data.

    python scripts/retrain.py [--no-promote]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import mlflow
import numpy as np
import torch
from finetune_ablation import cache_hidden, run
from package_model import build, register_bundle
from simulate_drift import shift_vocabulary, test_cvs

from src.evaluation import common, stats
from src.serving.predictor import Predictor

DRIFT_SHARE = 0.35
NEW_SAMPLES = 600


def hidden_states(texts, backbone, tokenizer, length):
    """Input of the trained block for new texts, as ``cache_hidden`` does for the splits."""
    batch = tokenizer(texts, truncation=True, max_length=length, padding="max_length", return_tensors="pt")
    hidden = torch.zeros(len(texts), length, 768, dtype=torch.float16)
    with torch.no_grad():
        for start in range(0, len(texts), 16):
            ids, mask = batch["input_ids"][start:start + 16], batch["attention_mask"][start:start + 16]
            width = int(mask.sum(dim=1).max())
            output = backbone(input_ids=ids[:, :width], attention_mask=mask[:, :width], output_hidden_states=True)
            hidden[start:start + 16, :width] = output.hidden_states[-2].half()
    return hidden, batch["attention_mask"]


def evaluate(predictor: Predictor, texts: list[str], labels: list[int]) -> float:
    guess = [predictor.labels.index(predictor.predict(t)["prediction"]) for t in texts]
    return stats.macro_f1(np.array(labels), np.array(guess), len(predictor.labels))


def main(argv: list[str] | None = None) -> None:
    from transformers import AutoModel, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/params.yaml")
    parser.add_argument("--no-promote", action="store_true")
    args = parser.parse_args(argv)
    config = common.load_config(args.config)
    rules = config["task6"]["retraining"]
    name = config["model"]["encoders"]["text"]["name"]
    backbone = AutoModel.from_pretrained(name, attn_implementation="eager").eval()
    tokenizer = AutoTokenizer.from_pretrained(name)
    records, labels, _ = common.records_for(config)
    length = config["task5"]["finetune"]["max_length"]
    data = {split: cache_hidden(config, split, backbone, tokenizer) for split in records}

    # New labelled production data.
    champion = Predictor(ROOT / config["task6"]["bundle_dir"])
    rng = np.random.default_rng(11)
    train_texts = common.texts_of(config, "train")
    chosen = rng.choice(len(train_texts), NEW_SAMPLES, replace=False)
    new_texts = [shift_vocabulary(train_texts[i], DRIFT_SHARE, rng) for i in chosen]
    mean, std = champion.scaling["mean"], champion.scaling["std"]
    new_records = []
    for index, text in zip(chosen, new_texts):
        features = champion.derive_features(text)
        values = torch.tensor([features[n] for n in champion.feature_names], dtype=torch.float32)
        new_records.append({**records["train"][index], "tabular": (values - mean) / std})
    hidden, mask = hidden_states(new_texts, backbone, tokenizer, length)
    data["train"] = (torch.cat([data["train"][0], hidden]), torch.cat([data["train"][1], mask]))
    records["train"] = records["train"] + new_records

    settings = common.variant_config(config, common.FINAL, common.best_params(config)[common.FINAL])
    checkpoint = ROOT / "models" / "challenger" / "challenger.pt"  # outside the DVC output of task 5
    training = run(config, settings, backbone.transformer.layer[-1], data, records, len(labels), 42, True,
                   checkpoint, labels)
    bundle = ROOT / "models" / "challenger_bundle"
    build(config, checkpoint, bundle, report_name=None)
    challenger = Predictor(bundle)

    texts, categories = test_cvs()
    truth = [labels.index(c) for c in categories]
    holdout_rng = np.random.default_rng(1234)
    drifted = [shift_vocabulary(t, DRIFT_SHARE, holdout_rng) for t in texts]
    scores = {who: {"clean_macro_f1": evaluate(model, texts, truth),
                    "drifted_macro_f1": evaluate(model, drifted, truth)}
              for who, model in (("champion", champion), ("challenger", challenger))}
    gain = {k: scores["challenger"][k] - scores["champion"][k] for k in scores["champion"]}
    passed = (gain["clean_macro_f1"] >= rules["min_macro_f1_gain"]
              and gain["drifted_macro_f1"] >= rules["min_drift_gain"])

    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    alias = "champion" if passed and not args.no_promote else "challenger"
    version = register_bundle(bundle, alias)
    report = {"new_labelled_samples": NEW_SAMPLES, "new_word_share": DRIFT_SHARE, "training": training,
              "scores": scores, "gain": gain, "rules": rules, "criteria_met": passed,
              "registered_version": version, "alias": alias}
    out = ROOT / config["task6"]["output_dir"]
    (out / "retraining.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
