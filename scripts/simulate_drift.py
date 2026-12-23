"""Task 6, part D.3: a production stream whose vocabulary progressively changes.

Test CVs are replayed in windows; in each window a growing share of the words is replaced by
terms that the training corpus does not contain. The same detectors and thresholds as the
monitoring service are applied. ``--url`` additionally sends the stream to a running API.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.common.config import load_config
from src.monitoring import drift

NEW_TERMS = ["kubernetes", "terraform", "copilot", "genai", "langchain", "lakehouse", "observability", "devsecops", "fintech", "tiktok", "metaverse", "blockchain", "nocode", "upskilling", "cryptoasset", "webhook", "microservices", "prompting", "chatbot", "serverless", "telehealth", "omnichannel", "reskilling", "cyberresilience"]
SHARES = (0.0, 0.0, 0.0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.6)


def shift_vocabulary(text: str, share: float, rng: np.random.Generator) -> str:
    """Replace ``share`` of the words of a CV by new jargon."""
    words = text.split()
    for index in np.flatnonzero(rng.random(len(words)) < share):
        words[index] = NEW_TERMS[rng.integers(len(NEW_TERMS))]
    return " ".join(words)


def test_cvs() -> tuple[list[str], list[str]]:
    frame = pd.read_csv(ROOT / "data/processed/splits/test.csv", encoding="utf-8-sig")
    frame = frame[frame["Resume_str"].fillna("").str.strip() != ""]
    return frame["Resume_str"].tolist(), frame["Category"].tolist()


def main(argv: list[str] | None = None) -> None:
    from src.serving.predictor import Predictor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)
    config = load_config()["task6"]
    size = config["monitoring"]["window"]
    bundle = ROOT / config["bundle_dir"]
    predictor, reference = Predictor(bundle), drift.load(bundle / "reference.pt")
    texts, categories = test_cvs()
    rng = np.random.default_rng(args.seed)
    windows, columns = [], predictor.feature_names
    current_first = current_last = None
    for number, share in enumerate(SHARES, 1):
        rows = []
        for index in rng.choice(len(texts), size):
            text = shift_vocabulary(texts[index], share, rng)
            if args.url:
                import requests

                answer = requests.post(f"{args.url}/predict", json={"resume_text": text}, timeout=300).json()
                requests.post(f"{args.url}/feedback", timeout=60,
                              json={"request_id": answer["request_id"], "label": categories[index]})
            result = predictor.predict(text)
            rows.append({"features": [result["_features"][n] for n in columns],
                         "projection": drift.project(reference, result["_embedding"]).tolist(),
                         "prediction": predictor.labels.index(result["prediction"]),
                         "confidence": result["confidence"], "missing_text": False, "missing_tabular": False,
                         "unseen_rate": drift.unseen_rate(reference, text),
                         "label": predictor.labels.index(categories[index])})
        report = drift.evaluate(reference, rows, reference["thresholds"])
        report["metrics"].pop("drifted_features", None)
        windows.append({"window": number, "new_word_share": share, **report["metrics"], "alerts": report["alerts"]})
        print(number, share, report["alerts"], round(report["metrics"]["macro_f1"], 3), flush=True)
        table = pd.DataFrame([r["features"] for r in rows], columns=columns)
        table["confidence"] = [r["confidence"] for r in rows]
        table["prediction"] = [predictor.labels[r["prediction"]] for r in rows]
        if number == 1:
            current_first = table
        current_last = table

    out = ROOT / config["output_dir"]
    out.mkdir(parents=True, exist_ok=True)
    first_alert = next((w["window"] for w in windows if w["new_word_share"] > 0 and w["alerts"]), None)
    false_alarms = sum(bool(w["alerts"]) for w in windows if w["new_word_share"] == 0)
    result = {"window_size": size, "thresholds": reference["thresholds"], "windows": windows,
              "first_window_alerting_after_drift_start": first_alert, "false_alarm_windows": false_alarms,
              "drift_starts_at_window": next(i for i, s in enumerate(SHARES, 1) if s > 0)}
    (out / "drift_scenario.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    plot(out / "drift_scenario.png", windows, reference["thresholds"])
    evidently_report(out / "evidently_drift.html", current_first, current_last)


def plot(path: Path, windows: list[dict], thresholds: dict) -> None:
    titles = {"unseen_word_rate": "Part de mots inconnus", "text_domain_auc": "Texte : classifieur de domaine (AUC)",
              "tabular_drift_share": "Structurée : part de variables en dérive",
              "prediction_psi": "Classes prédites (PSI)", "confidence_ks": "Confiance (KS)",
              "macro_f1": "Macro-F1 (étiquettes simulées)"}
    figure, axes = plt.subplots(2, 3, figsize=(13, 7))
    numbers = [w["window"] for w in windows]
    for axis, (signal, title) in zip(axes.flat, titles.items()):
        axis.plot(numbers, [w.get(signal, np.nan) for w in windows], marker="o", markersize=4)
        if signal in thresholds:
            axis.axhline(thresholds[signal], color="red", linestyle="--", label="seuil d'alerte")
            axis.legend(fontsize=8)
        axis.axvline(3.5, color="grey", linestyle=":")
        axis.set(title=title, xlabel="fenêtre")
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def evidently_report(path: Path, reference: pd.DataFrame, current: pd.DataFrame) -> None:
    """Readable per-column drift report: undrifted first window against the last one."""
    from evidently import Report
    from evidently.presets import DataDriftPreset

    Report([DataDriftPreset()]).run(current_data=current, reference_data=reference).save_html(str(path))


if __name__ == "__main__":
    main()
