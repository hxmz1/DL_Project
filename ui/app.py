"""Demonstration interface: it only calls the API."""

from __future__ import annotations

import os

import requests
import streamlit as st

API = os.environ.get("API_URL", "http://localhost:8000")
EXAMPLE = ("Head Chef. Summary: chef with 10 years of experience in fine dining kitchens. "
           "Skills: menu planning, food safety, kitchen management, inventory, culinary training.")

st.set_page_config(page_title="Catégorie d'un CV", page_icon="📄")
st.title("Proposer une catégorie de métier pour un CV")
st.warning("Outil pédagogique d'aide au rangement : il ne doit pas servir à accepter, refuser ou classer "
           "des candidats. Le texte saisi n'est pas conservé.")


def call(path: str, payload: dict | None = None) -> dict | None:
    try:
        response = (requests.post(f"{API}{path}", json=payload, timeout=120) if payload is not None
                    else requests.get(f"{API}{path}", timeout=30))
    except requests.RequestException as error:
        st.error(f"API injoignable : {error.__class__.__name__}")
        return None
    if not response.ok:
        st.error(f"Erreur {response.status_code} : {response.json().get('detail')}")
        return None
    return response.json()


info = st.session_state.get("info") or call("/model-info")
if info:
    st.session_state["info"] = info
    st.caption(f"Modèle {info['name']}:{info['version']}, macro-F1 de test "
               f"{info['reference_metrics'].get('test_macro_f1', 0):.3f}")

uploaded = st.file_uploader("CV au format .txt (facultatif)", type=["txt"])
default = uploaded.read().decode("utf-8", errors="replace") if uploaded else st.session_state.get("text", "")
if st.button("Charger un exemple"):
    st.session_state["text"] = EXAMPLE
    default = EXAMPLE
text = st.text_area("Modalité texte (CV en anglais)", value=default, height=220)
mode = st.radio("Modalité structurée", ["Calculée à partir du texte", "Absente", "Saisie"], horizontal=True)

features = None
if mode == "Saisie" and info:
    st.caption("Profil et similarités aux groupes de métiers O*NET.")
    columns = st.columns(3)
    features = {name: columns[i % 3].number_input(name, value=0.0, format="%.4f")
                for i, name in enumerate(info["structured_feature_names"])}

left, right = st.columns(2)
predict, explain = left.button("Prédire", type="primary"), right.button("Expliquer")
if predict or explain:
    payload = {"derive_structured": mode == "Calculée à partir du texte"}
    if text.strip():
        payload["resume_text"] = text
    if features:
        payload["structured_features"] = features
    result = call("/explain" if explain else "/predict", payload)
    if result and predict:
        st.success(f"{result['prediction']} (confiance {result['confidence']:.0%})")
        st.write(f"Modalités utilisées : {', '.join(result['modalities_used'])}. "
                 f"Absentes : {', '.join(result['missing_modalities']) or 'aucune'}.")
        st.json(result)
    elif result:
        st.success(f"{result['prediction']} (probabilité {result['probability']:.0%})")
        st.subheader("Contribution de chaque modalité (Shapley)")
        st.bar_chart(result["modality_contributions"])
        if result["words"]:
            st.subheader("Mots qui appuient la prédiction")
            st.table(result["words"])
        if result["structured_features"]:
            st.subheader("Variables structurées les plus influentes")
            st.table(result["structured_features"])
