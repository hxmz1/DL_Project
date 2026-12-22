"""Structured (numeric) modality of the candidate, derived from the CV text only.

Two families of features:
- profile counts read from the CV (experience, degree, skills, sections...);
- TF-IDF similarity between the CV and O*NET occupations, one value per SOC major group.

The Kaggle ``Category`` label is never read here.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.common.config import PROJECT_ROOT, load_config

SECTIONS = ("summary", "experience", "education", "skills", "certification", "accomplishments",
            "highlights", "languages", "interests", "projects", "awards", "publications")
DEGREES = ((4, r"\b(ph\.?d|doctorate|doctoral)\b"),
           (3, r"\b(master'?s?|mba|m\.s\.|msc)\b"),
           (2, r"\b(bachelor'?s?|b\.s\.|b\.a\.|bsc|bba)\b"),
           (1, r"\b(associate'?s?|diploma|high school)\b"))
PROFILE_NAMES = ("years_experience", "degree_level", "n_skills", "n_sections", "n_words",
                 "n_date_ranges", "n_certifications", "n_numbers", "management_terms", "avg_word_length")


def _years_experience(text: str) -> float:
    stated = [int(value) for value in re.findall(r"\b(\d{1,2})\+?\s+years?\b", text)]
    years = [int(value) for value in re.findall(r"\b(19[7-9]\d|20[0-4]\d)\b", text)]
    span = max(years) - min(years) if years else 0
    return float(min(max([span, *stated], default=0), 50))


def extract_resume_features(text: str) -> dict[str, float]:
    """Numeric profile of one CV; an empty CV yields zeros."""
    lowered = str(text or "").lower()
    words = lowered.split()
    if not words:
        return {name: 0.0 for name in PROFILE_NAMES}
    skills_block = lowered.rsplit("skills", 1)[1][:2000] if "skills" in lowered else ""
    skills = {item.strip() for item in re.split(r"[,;•|]|\s{2,}", skills_block) if 1 < len(item.strip()) <= 40}
    return {
        "years_experience": _years_experience(lowered),
        "degree_level": float(next((level for level, pattern in DEGREES if re.search(pattern, lowered)), 0)),
        "n_skills": float(min(len(skills), 100)),
        "n_sections": float(sum(section in lowered for section in SECTIONS)),
        "n_words": float(len(words)),
        "n_date_ranges": float(len(re.findall(r"(?:19|20)\d{2}\s*(?:to|-|–)\s*", lowered))),
        "n_certifications": float(len(re.findall(r"\bcertifi\w+", lowered))),
        "n_numbers": float(len(re.findall(r"\b\d+\b", lowered))),
        "management_terms": float(len(re.findall(r"\b(manag\w+|lead\w*|supervis\w+|director)\b", lowered))),
        "avg_word_length": float(np.mean([len(word) for word in words])),
    }


class ONetMatcher:
    """TF-IDF similarity between CVs and O*NET occupations, pooled by SOC major group."""

    def fit(self, occupations: pd.DataFrame, extra: pd.DataFrame | None = None) -> ONetMatcher:
        documents = occupations["Title"].fillna("") + " " + occupations["Description"].fillna("")
        if extra is not None:
            grouped = extra.groupby("O*NET-SOC Code")["text"].apply(" ".join)
            documents = documents + " " + occupations["O*NET-SOC Code"].map(grouped).fillna("")
        groups = occupations["O*NET-SOC Code"].astype(str).str[:2]
        self.groups = sorted(groups.unique())
        self.members = [np.flatnonzero(groups.to_numpy() == group) for group in self.groups]
        # Vocabulary and IDF come from O*NET only: nothing is fitted on the CV corpus.
        self.vectorizer = TfidfVectorizer(stop_words="english", sublinear_tf=True, max_features=30000)
        self.matrix = self.vectorizer.fit_transform(documents)
        return self

    def transform(self, texts: list[str]) -> np.ndarray:
        similarities = (self.vectorizer.transform(texts) @ self.matrix.T).toarray()
        return np.stack([similarities[:, index].max(axis=1) for index in self.members], axis=1)

    @property
    def names(self) -> list[str]:
        return [f"onet_sim_{group}" for group in self.groups]


def build_feature_table(frame: pd.DataFrame, matcher: ONetMatcher) -> pd.DataFrame:
    texts = frame["Resume_str"].fillna("").astype(str).tolist()
    profile = pd.DataFrame([extract_resume_features(text) for text in texts])
    similarity = pd.DataFrame(matcher.transform(texts), columns=matcher.names)
    table = pd.concat([frame[["ID"]].reset_index(drop=True), profile, similarity], axis=1)
    table["has_tabular"] = [bool(text.strip()) for text in texts]
    return table


def check_modality_consistency(split: pd.DataFrame, table: pd.DataFrame) -> None:
    """Every candidate of a split has exactly one row of numeric features, with no label in it."""
    if not table["ID"].is_unique:
        raise ValueError("Duplicate candidate IDs in the structured features.")
    missing = set(split["ID"]) - set(table["ID"])
    if missing:
        raise ValueError(f"{len(missing)} candidates have no structured features.")
    if "Category" in table.columns:
        raise ValueError("The label must not be part of the structured features.")
    numeric = table.drop(columns=["ID"]).to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("Structured features contain non-finite values.")


def _onet_extra_text(onet_dir: Path) -> pd.DataFrame:
    frames = []
    for filename, column in (("task_statements.csv", "Task"), ("software_skills.csv", "Workplace Example")):
        frame = pd.read_csv(onet_dir / filename, encoding="utf-8-sig")
        frames.append(frame[["O*NET-SOC Code", column]].rename(columns={column: "text"}).dropna())
    return pd.concat(frames, ignore_index=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build the structured modality for each split.")
    parser.add_argument("--config", default="configs/params.yaml")
    args = parser.parse_args(argv)
    paths = load_config(args.config)["paths"]
    onet_dir = PROJECT_ROOT / paths["interim"]["onet_dir"]
    occupations = pd.read_csv(onet_dir / "occupations.csv", encoding="utf-8-sig")
    matcher = ONetMatcher().fit(occupations, _onet_extra_text(onet_dir))
    output = PROJECT_ROOT / paths["processed"]["tabular_dir"]
    output.mkdir(parents=True, exist_ok=True)
    for split in ("train", "validation", "test"):
        frame = pd.read_csv(PROJECT_ROOT / paths["processed"]["splits_dir"] / f"{split}.csv", encoding="utf-8-sig")
        table = build_feature_table(frame, matcher)
        check_modality_consistency(frame, table)
        table.to_csv(output / f"{split}.csv", index=False)
        print(f"{split}: {len(table)} candidates, {table.shape[1] - 2} features")


if __name__ == "__main__":
    main()
