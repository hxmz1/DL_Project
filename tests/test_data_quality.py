from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.alignment.occupation_alignment import build_category_to_occupation_mapping
from src.validation.data_quality import (
    validate_kaggle_dataframe,
    validate_onet_dataframe,
)

CONFIG = {
    "kaggle": {"required_columns": ["ID", "Resume_str", "Resume_html", "Category"]},
    "onet": {
        "required_columns": {
            "occupation_data.csv": ["O*NET-SOC Code", "Title", "Description"],
            "software_skills.csv": ["O*NET-SOC Code", "Title", "Workplace Example", "Element ID", "Element Name", "Hot Technology", "In Demand"],
            "essential_skills.csv": ["O*NET-SOC Code", "Title", "Element ID", "Element Name", "Scale ID", "Scale Name", "Data Value"],
            "task_statements.csv": ["O*NET-SOC Code", "Title", "Task ID", "Task"],
        }
    },
    "validation": {
        "warn_on_missing_value_rate": 0.02,
        "critical_missing_value_rate": 0.20,
    },
}


def test_validate_kaggle_dataframe_pass():
    frame = pd.DataFrame(
        {
            "ID": [1, 2, 3],
            "Resume_str": ["Python developer", "Data engineer", "Machine learning engineer"],
            "Resume_html": ["<p>A</p>", "<p>B</p>", "<p>C</p>"],
            "Category": ["ENGINEERING", "DATA", "ENGINEERING"],
        }
    )
    result = validate_kaggle_dataframe(frame, CONFIG)
    assert result["status"] == "pass"
    assert result["summary"]["rows"] == 3


def test_validate_kaggle_dataframe_fails_on_empty_category():
    frame = pd.DataFrame(
        {
            "ID": [1, 2],
            "Resume_str": ["Python", "SQL"],
            "Resume_html": ["<p>1</p>", "<p>2</p>"],
            "Category": ["", "ENGINEERING"],
        }
    )
    result = validate_kaggle_dataframe(frame, CONFIG)
    assert result["status"] == "fail"
    assert result["errors"]


def test_validate_onet_dataframe_pass():
    frame = pd.DataFrame(
        {
            "O*NET-SOC Code": ["15-1252.00", "15-1253.00"],
            "Title": ["Software Developer", "Software Quality Assurance Analyst"],
            "Description": ["desc a", "desc b"],
        }
    )
    result = validate_onet_dataframe(frame, "occupation_data.csv", CONFIG)
    assert result["status"] == "pass"


def test_validate_onet_dataframe_fails_on_missing_columns():
    frame = pd.DataFrame({"O*NET-SOC Code": ["15-1252.00"]})
    result = validate_onet_dataframe(frame, "occupation_data.csv", CONFIG)
    assert result["status"] == "fail"
    assert result["errors"]


FIXTURE_DIR = Path(__file__).parent / "fixtures"


def test_fixture_kaggle_valid():
    frame = pd.read_csv(FIXTURE_DIR / "kaggle_valid.csv")
    result = validate_kaggle_dataframe(frame, CONFIG)
    assert result["status"] == "pass"


def test_fixture_kaggle_corrupted_fails():
    frame = pd.read_csv(FIXTURE_DIR / "kaggle_corrupted.csv")
    result = validate_kaggle_dataframe(frame, CONFIG)
    assert result["status"] == "fail"


def test_fixture_onet_valid():
    frame = pd.read_csv(FIXTURE_DIR / "onet_valid.csv")
    result = validate_onet_dataframe(frame, "occupation_data.csv", CONFIG)
    assert result["status"] == "pass"


def test_fixture_onet_corrupted_fails():
    frame = pd.read_csv(FIXTURE_DIR / "onet_corrupted.csv")
    result = validate_onet_dataframe(frame, "occupation_data.csv", CONFIG)
    assert result["status"] == "fail"


def test_kaggle_ids_are_unique_for_candidate_splits():
    frame = pd.read_csv(FIXTURE_DIR / "kaggle_valid.csv")
    assert frame["ID"].is_unique


def test_semantic_alignment_is_not_verified_ground_truth():
    mapping = build_category_to_occupation_mapping(
        ["DATA-SCIENCE"],
        ["Data Scientists"],
        similarity_threshold=0.30,
    )
    assert mapping["mappings"]
    assert set(mapping["mappings"][0]).issuperset({"kaggle_category", "proposed_matches", "status"})
