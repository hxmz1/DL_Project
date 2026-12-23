"""Self-contained folder holding everything inference needs; it is logged to MLflow as one artifact."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import torch

ONET_FILES = ("occupations", "task_statements", "software_skills")


def write(folder: Path, *, model, backbone, tokenizer, settings: dict, labels: list[str],
          scaling: dict[str, torch.Tensor], onet: dict[str, pd.DataFrame], info: dict[str, Any]) -> None:
    folder = Path(folder)
    backbone.save_pretrained(folder / "backbone")
    tokenizer.save_pretrained(folder / "backbone")
    input_dims = {"text": backbone.config.hidden_size, "tabular": len(scaling["mean"])}
    torch.save({"model_state_dict": model.state_dict(), "model": settings["model"], "input_dims": input_dims,
                "scaling": scaling}, folder / "head.pt")
    for name in ONET_FILES:
        onet[name].to_csv(folder / f"onet_{name}.csv", index=False)
    (folder / "manifest.json").write_text(
        json.dumps({"labels": list(labels), **info}, indent=2), encoding="utf-8")
