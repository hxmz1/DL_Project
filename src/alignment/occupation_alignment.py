"""Exploratory category-to-occupation proposals. Never used as a label or as ground truth."""

from __future__ import annotations

import json
import re
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.common.config import PROJECT_ROOT, load_config


def normalize_category_label(value: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", str(value).lower()).split())


def build_category_to_occupation_mapping(
    kaggle_categories: list[str], occupation_titles: list[str], similarity_threshold: float = 0.10,
    max_candidates: int = 5, category_documents: dict[str, str] | None = None,
    occupation_documents: list[str] | None = None,
) -> dict:
    """Rank occupations by TF-IDF cosine of texts; fall back to label spelling without documents."""
    if category_documents and occupation_documents:
        vectorizer = TfidfVectorizer(stop_words="english", sublinear_tf=True, max_features=30000)
        occupations = vectorizer.fit_transform(occupation_documents)
        categories = vectorizer.transform([category_documents[name] for name in kaggle_categories])
        scores = (categories @ occupations.T).toarray()
    else:
        scores = [[SequenceMatcher(None, normalize_category_label(category), normalize_category_label(title)).ratio()
                   for title in occupation_titles] for category in kaggle_categories]

    mappings = []
    for category, row in zip(kaggle_categories, scores):
        ranked = sorted(zip(occupation_titles, row), key=lambda item: item[1], reverse=True)[:max_candidates]
        best = float(ranked[0][1]) if ranked else 0.0
        mappings.append({
            "kaggle_category": category,
            "best_similarity": round(best, 4),
            "proposed_matches": [{"occupation_title": title, "similarity": round(float(score), 4)}
                                 for title, score in ranked],
            "status": "probable" if best >= similarity_threshold else "unmatched",
            "threshold": similarity_threshold,
        })
    probable = sum(item["status"] == "probable" for item in mappings)
    return {"category_count": len(kaggle_categories), "occupation_count": len(occupation_titles),
            "proposed_mappings": probable, "unmatched_categories": len(mappings) - probable, "mappings": mappings}


def generate_alignment_report(kaggle_csv_path, onet_csv_path, output_json, output_md, threshold: float = 0.10) -> dict:
    kaggle = pd.read_csv(kaggle_csv_path, encoding="utf-8-sig")
    onet = pd.read_csv(onet_csv_path, encoding="utf-8-sig").drop_duplicates("Title").sort_values("Title")
    categories = sorted(kaggle["Category"].dropna().astype(str).unique())
    documents = kaggle.fillna({"Resume_str": ""}).groupby("Category")["Resume_str"].apply(" ".join).to_dict()
    report = build_category_to_occupation_mapping(
        categories, onet["Title"].astype(str).tolist(), threshold,
        category_documents=documents,
        occupation_documents=(onet["Title"].fillna("") + " " + onet["Description"].fillna("")).tolist())
    report["methodology"] = (
        "TF-IDF cosine similarity between the training CVs of each category and O*NET titles and descriptions.")
    report["limitations"] = [
        "Category-level proposals only: no CV is linked to an occupation by a verified relation.",
        "Built with training labels for documentation; it is never a model input.",
    ]
    Path(output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(output_json).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = ["# Rapport d'alignement multimodal (exploratoire)", "", report["methodology"], "",
             *[f"- {item}" for item in report["limitations"]], "",
             "| Catégorie | Métiers O*NET proposés (similarité) |", "|---|---|"]
    for item in report["mappings"]:
        matches = ", ".join(f"{m['occupation_title']} ({m['similarity']:.2f})" for m in item["proposed_matches"][:3])
        lines.append(f"| {item['kaggle_category']} | {matches} |")
    Path(output_md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def main() -> None:
    config = load_config()
    generate_alignment_report(
        PROJECT_ROOT / config["paths"]["processed"]["splits_dir"] / "train.csv",
        PROJECT_ROOT / config["paths"]["interim"]["onet_dir"] / "occupations.csv",
        PROJECT_ROOT / config["alignment"]["report_path"],
        PROJECT_ROOT / config["alignment"]["markdown_path"],
        threshold=config["alignment"]["similarity_threshold"])


if __name__ == "__main__":
    main()
