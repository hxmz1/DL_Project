"""Demonstration interface, with the API replaced by canned answers."""

from __future__ import annotations

import pytest
import requests
from streamlit.testing.v1 import AppTest

from src.common.config import PROJECT_ROOT

INFO = {"name": "cv-fusion", "version": 2, "reference_metrics": {"test_macro_f1": 0.739},
        "labels": ["CHEF", "ENGINEERING", "INFORMATION-TECHNOLOGY"],
        "structured_feature_names": ["n_words", "onet_sim_15"]}
PREDICTION = {"prediction": "ENGINEERING", "confidence": 0.6, "request_id": "abc", "modalities_used": ["text"],
              "missing_modalities": ["tabular"], "model_version": "cv-fusion:2", "latency_ms": 200.0,
              "top": [{"label": "ENGINEERING", "probability": 0.6},
                      {"label": "INFORMATION-TECHNOLOGY", "probability": 0.25},
                      {"label": "CHEF", "probability": 0.05}],
              "warnings": ["low_confidence", "not_english", "text_truncated"], "text_read_share": 0.73}
EXPLANATION = {"prediction": "ENGINEERING", "probability": 0.6,
               "modality_contributions": {"text": 0.4, "tabular": 0.1}, "words": [],
               "structured_features": [{"name": "onet_sim_15", "score": 0.3, "value": 0.05},
                                       {"name": "n_words", "score": 0.1, "value": 300.0}]}


class Answer:
    ok, status_code = True, 200

    def __init__(self, body):
        self.body = body

    def json(self):
        return self.body


@pytest.fixture
def posted(monkeypatch):
    calls = []
    bodies = {"/predict": PREDICTION, "/explain": EXPLANATION, "/feedback": {"status": "recorded"}}

    def post(url, json, timeout):
        path = "/" + url.rsplit("/", 1)[1]
        calls.append((path, json))
        return Answer(bodies[path])

    monkeypatch.setattr(requests, "get", lambda url, timeout: Answer(INFO))
    monkeypatch.setattr(requests, "post", post)
    return calls


def run(button: str) -> AppTest:
    app = AppTest.from_file(str(PROJECT_ROOT / "ui" / "app.py"), default_timeout=60).run()
    app.text_area[0].input("chef menu")
    next(b for b in app.button if b.label == button).click()
    return app.run()


def shown(app: AppTest) -> str:
    elements = [*app.markdown, *app.success, *app.warning, *app.info, *app.caption]
    return "\n".join(element.value for element in elements)


def test_three_categories_and_warnings_replace_the_raw_answer(posted):
    app = run("Prédire")
    text = shown(app)
    for expected in ("INFORMATION-TECHNOLOGY", "25 %", "incertain", "anglais", "73 %"):
        assert expected in text
    assert not app.json


def test_a_correction_is_sent_to_the_api(posted):
    app = run("Prédire")
    app.selectbox[0].select("INFORMATION-TECHNOLOGY").run()
    next(b for b in app.button if b.label == "Envoyer la correction").click()
    app.run()
    assert posted[-1] == ("/feedback", {"request_id": "abc", "label": "INFORMATION-TECHNOLOGY"})
    assert "Correction enregistrée" in shown(app)


def test_the_result_is_hidden_once_the_text_changes(posted):
    app = run("Prédire")
    app.text_area[0].input("another CV").run()
    assert "INFORMATION-TECHNOLOGY" not in shown(app)


def test_variables_have_readable_names(posted):
    app = run("Expliquer")
    table = app.table[0].value.to_string()
    assert "Informatique et mathématiques" in table and "Nombre de mots" in table
    assert "onet_sim" not in table
