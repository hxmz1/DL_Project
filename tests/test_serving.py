"""Inference bundle: same preprocessing as training, missing modalities, input checks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.tabular_features import ONetMatcher, build_feature_table
from src.preprocessing.text_preprocessing import normalize_whitespace
from src.serving.predictor import Predictor
from tests.serving_fixtures import make_bundle, onet_tables

CV = "Summary  chef with 10 years experience\n\nSkills menu, food, kitchen"


@pytest.fixture(scope="module")
def predictor(tmp_path_factory):
    return Predictor(make_bundle(tmp_path_factory.mktemp("bundle")))


def training_row(text: str) -> pd.Series:
    """The structured row the training pipeline builds for the same CV."""
    tables = onet_tables()
    extra = pd.concat([tables["task_statements"].rename(columns={"Task": "text"}),
                       tables["software_skills"].rename(columns={"Workplace Example": "text"})])
    matcher = ONetMatcher().fit(tables["occupations"], extra)
    frame = pd.DataFrame({"ID": [1], "Resume_str": [normalize_whitespace(text)]})
    return build_feature_table(frame, matcher).drop(columns=["ID", "has_tabular"]).iloc[0]


def test_inference_builds_the_same_representation_as_the_training_pipeline(predictor):
    expected = training_row(CV)
    derived = predictor.derive_features(CV)
    assert list(derived) == list(expected.index)
    np.testing.assert_allclose(list(derived.values()), expected.to_numpy(dtype=float))


def test_both_modalities_are_used_when_text_is_given(predictor):
    result = predictor.predict(text=CV)
    assert result["modalities_used"] == ["text", "tabular"]
    assert result["missing_modalities"] == []
    assert result["structured_source"] == "derived_from_text"
    assert result["prediction"] in predictor.labels
    assert 0 < result["confidence"] <= 1


def test_text_only_and_structured_only(predictor):
    text_only = predictor.predict(text=CV, derive_structured=False)
    assert text_only["modalities_used"] == ["text"]
    assert text_only["missing_modalities"] == ["tabular"]
    features = predictor.derive_features(CV)
    structured_only = predictor.predict(features=features)
    assert structured_only["modalities_used"] == ["tabular"]
    assert structured_only["missing_modalities"] == ["text"]
    assert structured_only["structured_source"] == "provided"


def test_masked_modality_has_no_influence(predictor):
    """A missing modality is masked, as studied in task 5: its value cannot change the output."""
    features = predictor.derive_features(CV)
    changed = {name: value + 50 for name, value in features.items()}
    first = predictor.probabilities(CV, features, use_tabular=False)
    second = predictor.probabilities(CV, changed, use_tabular=False)
    np.testing.assert_allclose(first, second)


def test_nothing_to_predict_from_is_an_error(predictor):
    with pytest.raises(ValueError, match="at least one modality"):
        predictor.predict(text="   ")


def test_unknown_or_incomplete_features_are_rejected(predictor):
    features = predictor.derive_features(CV)
    with pytest.raises(ValueError, match="Unknown structured features"):
        predictor.predict(features={**features, "age": 30.0})
    features.pop("n_words")
    with pytest.raises(ValueError, match="Missing structured features: n_words"):
        predictor.predict(features=features)


def test_shapley_values_add_up_to_the_probability_gain(predictor):
    report = predictor.explain(CV)
    total = sum(report["modality_contributions"].values())
    assert total == pytest.approx(report["probability"] - report["probability_without_inputs"], abs=1e-6)
    assert report["words"] and report["structured_features"]


def test_bundle_option_is_where_the_package_is_built(tmp_path, monkeypatch):
    from scripts import package_model

    written = []
    monkeypatch.setattr(package_model, "load_config", lambda path: {"mlflow": {"tracking_uri": "unused"}})
    monkeypatch.setattr(package_model, "build", lambda config, out_bundle=None: written.append(out_bundle))
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "unused")

    package_model.main(["--no-register", "--bundle", str(tmp_path)])

    assert written == [tmp_path]


ENGLISH = "I have worked in the kitchen of a restaurant for ten years and I am skilled with the menu and the food. " * 2
FRENCH = "Développeuse web junior avec une première expérience dans la création d'applications et une bonne maîtrise. " * 3


def test_the_three_most_probable_classes_are_returned_in_order(predictor):
    result = predictor.predict(text=CV)
    probabilities = [item["probability"] for item in result["top"]]
    assert len(result["top"]) == 3 and probabilities == sorted(probabilities, reverse=True)
    assert result["top"][0] == {"label": result["prediction"], "probability": result["confidence"]}


@pytest.mark.parametrize("text, code, expected", [
    (FRENCH, "not_english", True),
    (ENGLISH, "not_english", False),
    ("Skills menu food kitchen", "not_english", False),  # too short to tell
    ("chef " * 600, "text_truncated", True),
    (ENGLISH, "text_truncated", False),
])
def test_warnings_about_the_text(predictor, text, code, expected):
    assert (code in predictor.predict(text=text)["warnings"]) is expected


def test_low_confidence_is_flagged_below_70_percent(predictor):
    result = predictor.predict(text=CV)  # a random model is never sure among three classes
    assert result["confidence"] < 0.7 and "low_confidence" in result["warnings"]


def test_share_of_the_text_the_model_reads(predictor):
    assert predictor.predict(text=ENGLISH)["text_read_share"] == 1.0
    assert predictor.predict(text="chef " * 1020)["text_read_share"] == pytest.approx(0.5, abs=0.01)
    assert predictor.predict(features=predictor.derive_features(CV))["text_read_share"] is None
