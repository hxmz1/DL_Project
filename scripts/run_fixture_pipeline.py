"""Reduced end-to-end run on synthetic fixtures: quality check, split, features, 1-epoch training.

Everything is written to a temporary directory; real data is never touched.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import yaml

from src import features, train
from src.common.config import load_config
from src.data import tabular_features
from src.preprocessing.data_split import split_from_config
from src.validation.data_quality import validate_kaggle_dataframe

FIXTURES = ROOT / "tests" / "fixtures" / "ci"


def main() -> None:
    config = load_config()
    frame = pd.read_csv(FIXTURES / "resumes.csv")
    if validate_kaggle_dataframe(frame, config)["status"] != "pass":
        raise SystemExit("Fixture quality validation failed.")

    with tempfile.TemporaryDirectory(prefix="ci_pipeline_", ignore_cleanup_errors=True) as temporary:
        work = Path(temporary)
        onet = work / "onet"
        onet.mkdir()
        for name in ("occupations", "task_statements", "software_skills"):
            shutil.copy(FIXTURES / f"{name}.csv", onet / f"{name}.csv")
        config["paths"]["interim"]["onet_dir"] = str(onet)
        config["paths"]["processed"].update(
            splits_dir=str(work / "splits"), tabular_dir=str(work / "tabular"), features_dir=str(work / "features"))
        config["paths"]["outputs"].update(
            model=str(work / "model.pt"), history=str(work / "history.json"), train_plots=str(work / "plots"))
        config["mlflow"]["tracking_uri"] = (work / "mlruns").as_uri()
        config["training"]["batch_size"] = 8
        path = work / "params.yaml"
        path.write_text(yaml.safe_dump(config), encoding="utf-8")

        statistics = split_from_config(config, FIXTURES / "resumes.csv", work / "splits")
        tabular_features.main(["--config", str(path)])
        features.main(["--config", str(path), "--device", "cpu"])
        train.main(["--config", str(path), "--epochs", "1", "--device", "cpu"])
        print(f"Fixture pipeline OK: {statistics['actual_row_counts']}")


if __name__ == "__main__":
    main()
