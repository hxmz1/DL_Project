"""Demonstration interface: it only calls the API."""

from __future__ import annotations

import os

import requests
import streamlit as st

API = os.environ.get("API_URL", "http://localhost:8000")
EXAMPLE = ("Head Chef. Summary: chef with 10 years of experience in fine dining kitchens. "
           "Skills: menu planning, food safety, kitchen management, inventory, culinary training.")

# Names shown instead of the column names of the model. O*NET groups follow the SOC major groups.
PROFILE_LABELS = {
    "years_experience": "Années d'expérience", "degree_level": "Niveau de diplôme",
    "n_skills": "Nombre de compétences", "n_sections": "Nombre de rubriques", "n_words": "Nombre de mots",
    "n_date_ranges": "Nombre de périodes datées", "n_certifications": "Mentions de certification",
    "n_numbers": "Nombre de valeurs chiffrées", "management_terms": "Termes d'encadrement",
    "avg_word_length": "Longueur moyenne des mots"}
ONET_GROUPS = {
    "11": "Direction", "13": "Gestion et finance", "15": "Informatique et mathématiques",
    "17": "Architecture et ingénierie", "19": "Sciences", "21": "Action sociale", "23": "Droit",
    "25": "Enseignement", "27": "Arts, design et médias", "29": "Professions de santé",
    "31": "Aide aux soins", "33": "Sécurité et protection", "35": "Restauration",
    "37": "Entretien des bâtiments", "39": "Services à la personne", "41": "Vente",
    "43": "Administratif", "45": "Agriculture et pêche", "47": "Construction",
    "49": "Installation et réparation", "51": "Production", "53": "Transport", "55": "Militaire"}


def readable(name: str) -> str:
    if name.startswith("onet_sim_"):
        group = name.removeprefix("onet_sim_")
        return f"Proximité avec les métiers : {ONET_GROUPS.get(group, group)}"
    return PROFILE_LABELS.get(name, name)


def percent(share: float) -> str:
    return f"{share * 100:.0f} %"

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
    features = {name: columns[i % 3].number_input(readable(name), value=0.0, format="%.4f", key=name)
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
    st.session_state["shown"] = (predict, payload, result) if result else None


def show_prediction(result: dict) -> None:
    st.success(f"Catégorie proposée : **{result['prediction']}** ({percent(result['confidence'])})")
    messages = {
        "low_confidence": "Résultat incertain (moins de 70 %) : à vérifier par une personne.",
        "not_english": "Ce CV ne semble pas être en anglais. Le modèle a été entraîné sur des CV en anglais : "
                       "le résultat n'est pas fiable.",
        "text_truncated": "CV trop long : le modèle n'en lit que le début, environ "
                          f"{percent(result.get('text_read_share') or 0)}."}
    for code in result.get("warnings", []):
        st.warning(messages.get(code, code))
    st.subheader("Les catégories les plus probables")
    for item in result["top"]:
        st.markdown(f"**{item['label']}** : {percent(item['probability'])}")
        st.progress(item["probability"])
    names = {"text": "texte", "tabular": "données structurées"}
    used = ", ".join(names[name] for name in result["modalities_used"])
    st.caption(f"Informations utilisées : {used}. Modèle {result['model_version']}, "
               f"réponse en {result['latency_ms']:.0f} ms.")

    label = st.selectbox("La bonne catégorie, si la proposition est fausse", info["labels"] if info else [],
                         index=None, placeholder="Choisir une catégorie", key=f"label-{result['request_id']}")
    send = st.button("Envoyer la correction", disabled=label is None)
    if send and call("/feedback", {"request_id": result["request_id"], "label": label}):
        st.success("Correction enregistrée, merci.")


def show_explanation(result: dict) -> None:
    st.success(f"{result['prediction']} (probabilité {percent(result['probability'])})")
    st.subheader("Contribution de chaque modalité (Shapley)")
    st.bar_chart(result["modality_contributions"])
    if result["words"]:
        st.subheader("Mots qui appuient la prédiction")
        st.table([{"Mot": w["word"], "Poids": round(w["score"], 3)} for w in result["words"]])
    if result["structured_features"]:
        st.subheader("Variables structurées les plus influentes")
        st.table([{"Variable": readable(f["name"]), "Valeur": round(f["value"], 3), "Effet": round(f["score"], 3)}
                  for f in result["structured_features"]])


# Kept across reruns (the correction button causes one), dropped as soon as the inputs change.
if st.session_state.get("shown"):
    was_prediction, sent, result = st.session_state["shown"]
    current = {"derive_structured": mode == "Calculée à partir du texte"}
    if text.strip():
        current["resume_text"] = text
    if features:
        current["structured_features"] = features
    if sent == current:
        (show_prediction if was_prediction else show_explanation)(result)
