import numpy as np
import pytest

from src.evaluation import stats


def test_bootstrap_interval_contains_the_point_estimate_and_is_reproducible():
    labels = np.array([0, 1, 2] * 40)
    predictions = labels.copy()
    predictions[::5] = (predictions[::5] + 1) % 3
    first = stats.bootstrap_ci(labels, predictions, 3, samples=300, seed=1)
    assert first == stats.bootstrap_ci(labels, predictions, 3, samples=300, seed=1)
    assert first["low"] <= first["estimate"] <= first["high"]
    assert first["estimate"] == pytest.approx(stats.macro_f1(labels, predictions, 3))


def test_mcnemar_counts_only_the_discordant_pairs():
    labels = np.zeros(20, dtype=int)
    first = np.zeros(20, dtype=int)
    second = np.zeros(20, dtype=int)
    second[:10] = 1
    result = stats.mcnemar_exact(labels, first, second)
    assert (result["first_only"], result["second_only"]) == (10, 0)
    assert result["p_value"] == pytest.approx(2 * 0.5**10)
    assert stats.mcnemar_exact(labels, first, first)["p_value"] == 1.0


def test_wilcoxon_on_identical_scores_is_not_significant():
    assert stats.wilcoxon_seeds([0.4, 0.5, 0.6], [0.4, 0.5, 0.6])["p_value"] == 1.0
    better = stats.wilcoxon_seeds([0.5 + i / 100 for i in range(10)], [0.4] * 10)
    assert better["p_value"] < 0.01


def test_calibration_error_is_zero_when_confidence_matches_accuracy():
    probabilities = np.tile([0.75, 0.25], (4, 1))
    assert stats.expected_calibration_error(probabilities, np.array([0, 0, 0, 1]))["ece"] == pytest.approx(0)
    assert stats.expected_calibration_error(probabilities, np.array([1, 1, 1, 1]))["ece"] == pytest.approx(0.75)


def test_shapley_values_add_up_to_the_gain_over_the_empty_model():
    values = stats.shapley_two(empty=0.1, first=0.5, second=0.3, both=0.8)
    assert values == pytest.approx((0.45, 0.25))
    assert sum(values) == pytest.approx(0.8 - 0.1)


def test_emap_keeps_an_additive_model_and_removes_a_pure_interaction():
    rng = np.random.default_rng(0)
    text, table = rng.normal(size=(6, 1, 2)), rng.normal(size=(1, 6, 2))
    additive = text + table
    diagonal = np.arange(6)
    assert stats.emap_projection(additive) == pytest.approx(additive[diagonal, diagonal])
    interaction = text * table
    interaction -= interaction.mean(axis=0, keepdims=True)
    interaction -= interaction.mean(axis=1, keepdims=True)
    assert stats.emap_projection(interaction) == pytest.approx(np.zeros((6, 2)), abs=1e-12)


def test_text_corruptions_are_reproducible_and_scale_with_their_level():
    import random

    from scripts.robustness import truncate, typos

    text = "managed a team of engineers for five years " * 20
    assert typos(text, 0.0, random.Random(1)) == text
    assert typos(text, 0.2, random.Random(1)) == typos(text, 0.2, random.Random(1)) != text
    assert len(truncate(text, 0.25).split()) == len(text.split()) // 4
    assert truncate(text, 1.0).split() == text.split()


def test_optuna_names_reach_the_configuration():
    from src.evaluation.common import overrides_from

    result = overrides_from({"encoder_lr": 0.1, "encoder_dropout": 0.2, "head_hidden": 64, "max_features": 9})
    assert result == {"training.encoder_lr": 0.1, "model.encoders.text.dropout": 0.2,
                      "model.encoders.tabular.dropout": 0.2, "model.head.hidden_dims": [64]}


def test_quoted_cv_starts_carry_no_address_or_link():
    from src.evaluation.common import redact

    text = "COACH www.linkedin.com/in/someone me@example.com https://x.org/a 555-123-4567 since 2012"
    assert redact(text) == "COACH [lien] [email] [lien] [telephone] since 2012"


def test_a_fine_tuned_checkpoint_gives_back_the_same_outputs(tmp_path):
    import torch

    from src.common.config import load_config
    from src.evaluation import common
    from src.models import MultimodalModel

    config = load_config("configs/params.yaml")
    settings = common.variant_config(config, "unimodal-texte")
    torch.manual_seed(0)
    model = MultimodalModel(settings, {"text": 768}, 3).eval()
    block = torch.nn.Linear(4, 4)
    path = tmp_path / "model.pt"
    common.save_finetuned(path, model, block, settings, {"text": 768}, ["a", "b", "c"])
    loaded, loaded_block, _ = common.load_finetuned(config, path, torch.nn.Linear(4, 4))
    inputs = {"text": torch.ones(2, 768)}
    assert torch.equal(loaded(inputs), model(inputs))
    assert torch.equal(loaded_block.weight, block.weight)
