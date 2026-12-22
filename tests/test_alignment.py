"""The exploratory alignment must compare content, not the spelling of labels."""
from src.alignment.occupation_alignment import build_category_to_occupation_mapping


def test_category_text_drives_the_proposed_occupations():
    mapping = build_category_to_occupation_mapping(
        ["APPAREL"], ["Tax Preparers", "Fashion Designers"],
        category_documents={"APPAREL": "garment fabric fashion clothing design collection"},
        occupation_documents=["prepare tax returns for individuals", "design clothing garments and fashion collections"],
        similarity_threshold=0.05)
    assert mapping["mappings"][0]["proposed_matches"][0]["occupation_title"] == "Fashion Designers"
