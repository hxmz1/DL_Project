"""Regression tests for the training engine (early stopping, class weights, CLI)."""
import pytest
import torch

from src.train import parse_args
from src.training.engine import EarlyStopping, class_weights


def test_early_stopping_follows_the_improving_validation_metric():
    stopper = EarlyStopping(metric="val_macro_f1", mode="max", patience=2)
    for epoch, value in enumerate([0.1, 0.2, 0.3, 0.4]):
        assert stopper.update({"macro_f1": value}, epoch) is True
    assert stopper.best_epoch == 3
    assert not stopper.should_stop


def test_early_stopping_stops_after_patience():
    stopper = EarlyStopping(metric="macro_f1", mode="max", patience=2)
    for epoch, value in enumerate([0.5, 0.4, 0.4]):
        stopper.update({"macro_f1": value}, epoch)
    assert stopper.best_epoch == 0 and stopper.should_stop


def test_early_stopping_rejects_unknown_metric():
    with pytest.raises(KeyError):
        EarlyStopping(metric="val_auc", mode="max", patience=2).update({"macro_f1": 1.0}, 0)


def test_class_weights_favour_rare_classes():
    weights = class_weights(torch.tensor([0, 0, 0, 1]), num_classes=2)
    assert weights[1] > weights[0]


def test_cli_accepts_the_flags_used_by_ci():
    args = parse_args(["--config", "x.yaml", "--epochs", "1", "--device", "cpu"])
    assert (args.config, args.epochs, args.device) == ("x.yaml", 1, "cpu")
