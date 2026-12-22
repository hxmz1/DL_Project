"""Tests for the structured (numeric) modality and cross-modal consistency."""
import pandas as pd
import pytest

from src.data.tabular_features import (
    ONetMatcher,
    build_feature_table,
    check_modality_consistency,
    extract_resume_features,
)

CV = ("HR MANAGER Summary 8 years of experience. Experience 01/2012 to 01/2016 Company. "
      "Education Master of Science. Skills Python, SQL, recruiting, payroll. Certification PMP.")

OCCUPATIONS = pd.DataFrame({
    "O*NET-SOC Code": ["13-1071.00", "15-1252.00"],
    "Title": ["Human Resources Specialists", "Software Developers"],
    "Description": ["Recruit screen interview payroll staff.", "Develop software python sql code."],
})


def test_features_are_read_from_the_text():
    features = extract_resume_features(CV)
    assert features["years_experience"] >= 8
    assert features["degree_level"] == 3  # master
    assert features["n_skills"] >= 4


def test_blank_text_gives_zero_features():
    assert set(extract_resume_features("").values()) == {0.0}


def test_table_never_uses_the_label():
    matcher = ONetMatcher().fit(OCCUPATIONS)
    frame = pd.DataFrame({"ID": [1], "Resume_str": [CV], "Category": ["HR"]})
    relabelled = frame.assign(Category=["CHEF"])
    first, second = build_feature_table(frame, matcher), build_feature_table(relabelled, matcher)
    assert "Category" not in first.columns
    pd.testing.assert_frame_equal(first, second)
    assert first.filter(like="onet_sim_").shape[1] == 2


def test_consistency_check_rejects_missing_candidates():
    splits = pd.DataFrame({"ID": [1, 2]})
    with pytest.raises(ValueError):
        check_modality_consistency(splits, pd.DataFrame({"ID": [1]}))
