"""Defence slides (reports/SOUTENANCE.pptx). Needs python-pptx."""

from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1] / "reports"
BLUE, DARK, WHITE = RGBColor(0, 62, 148), RGBColor(25, 30, 40), RGBColor(255, 255, 255)


def slide(deck, title, bullets=(), table=None, image=None, notes=""):
    page = deck.slides.add_slide(deck.slide_layouts[6])
    band = page.shapes.add_shape(1, 0, 0, deck.slide_width, Inches(1.05))
    band.fill.solid()
    band.fill.fore_color.rgb = BLUE
    band.line.fill.background()
    band.text_frame.text = title
    paragraph = band.text_frame.paragraphs[0]
    paragraph.font.size, paragraph.font.bold, paragraph.font.color.rgb = Pt(28), True, WHITE
    top = 1.3
    if bullets:
        frame = page.shapes.add_textbox(Inches(0.6), Inches(top), Inches(12.1), Inches(0.5 * len(bullets))).text_frame
        frame.word_wrap = True
        for index, text in enumerate(bullets):
            line = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
            line.text, line.font.size, line.font.color.rgb = "•  " + text, Pt(20), DARK
            line.space_after = Pt(8)
        top += 0.52 * len(bullets) + 0.2
    if table:
        shape = page.shapes.add_table(len(table), len(table[0]), Inches(0.9), Inches(top), Inches(11.5),
                                      Inches(0.42 * len(table)))
        for r, row in enumerate(table):
            for c, value in enumerate(row):
                cell = shape.table.cell(r, c)
                cell.text = value
                cell.text_frame.paragraphs[0].font.size = Pt(15)
        top += 0.45 * len(table) + 0.2
    if image:
        path = ROOT / image
        width, height = Image.open(path).size
        scale = min(12.3 / width, (7.3 - top) / height)
        page.shapes.add_picture(str(path), Inches((13.333 - width * scale) / 2), Inches(top),
                                Inches(width * scale), Inches(height * scale))
    page.notes_slide.notes_text_frame.text = notes


def main() -> None:
    deck = Presentation()
    deck.slide_width, deck.slide_height = Inches(13.333), Inches(7.5)
    slide(deck, "Assistant de présélection de candidatures",
          ["Projet 6, module Deep Learning, Université SESAME 2026-2027", "Hamza ATAOUI",
           "24 catégories de métiers, deux modalités : texte et variables structurées"],
          notes="Présenter le problème en une phrase et annoncer que le système n'est pas un outil de décision.")
    slide(deck, "Problème et données",
          ["Orienter un CV vers une famille de métiers ; jamais accepter ou refuser",
           "Kaggle Resume Dataset : 2 484 CV, 24 classes ; référentiel O*NET",
           "Texte du CV et 33 variables (profil et similarités métiers) dérivées du même CV",
           "Découpage 1 737 / 371 / 376, sans doublon entre parties ; métrique macro-F1"],
          notes="Dire franchement que la seconde modalité est dérivée de la première.")
    slide(deck, "Le système complet", image="figures/system.png",
          notes="Suivre les flèches : données, entraînement, registre, API, surveillance, réentraînement.")
    slide(deck, "Choix de la fusion (tâche 3)",
          ["Porte multimodale : une part apprise de chaque modalité, dimension par dimension",
           "Peu d'exemples, entrée structurée courte, modalité parfois absente",
           "Hypothèse à battre par la concaténation et la fusion tardive"], image="figures/architecture.png")
    slide(deck, "Première leçon : l'hypothèse n'est pas confirmée",
          table=[["Encodeur gelé, 10 graines", "Macro-F1 test"], ["TF-IDF + régression logistique", "0,614"],
                 ["Concaténation", "0,478 ± 0,012"], ["Texte seul", "0,463 ± 0,025"],
                 ["Fusion à porte", "0,458 ± 0,017"], ["Fusion tardive", "0,454 ± 0,021"],
                 ["Structurée seule", "0,416 ± 0,015"]],
          notes="40 essais Optuna par modèle, même budget. McNemar et Wilcoxon : porte et texte seul non distinguables.")
    slide(deck, "Le facteur limitant : l'encodeur gelé",
          ["Affiner un seul bloc de DistilBERT : environ +0,3 de macro-F1",
           "Fusion 0,739 ± 0,006 ; texte seul 0,741 ± 0,008 : la seconde modalité est redondante"],
          table=[["3 graines", "Gelé", "Dernier bloc affiné"], ["Texte seul", "0,473", "0,741"],
                 ["Fusion à porte", "0,423", "0,739"]])
    slide(deck, "Explicabilité",
          ["Shapley exact : texte 0,256, structurée 0,194 ; EMAP : presque pas d'interaction",
           "Fidélité : retirer les mots importants fait chuter la probabilité plus vite qu'au hasard"],
          image="task5/faithfulness.png", notes="Exemple : CV étiqueté ARTS prédit informatique, étiquette douteuse.")
    slide(deck, "Modèle déployé",
          ["Fusion à porte affinée : TF-IDF ne lit qu'une modalité, le service en exige deux",
           "Macro-F1 test 0,739, ECE 0,038 ; 91 % d'exactitude sur les 75 % de CV à confiance ≥ 0,7",
           "Faible sur les classes rares : BPO 0,00, AUTOMOBILE 0,18"], image="task6/served_confusion.png")
    slide(deck, "Empaquetage et API",
          ["MLflow pyfunc chargé par l'alias champion ; commit et version des données tracés",
           "Non-régression sur 747 CV : écart nul (variables et probabilités)",
           "/predict, /explain, /feedback, /health, /model-info, /metrics ; validation stricte"],
          table=[["Requêtes simultanées", "p50 (ms)", "p95 (ms)", "Requêtes/s"], ["1", "183", "234", "5,3"],
                 ["4", "428", "538", "9,2"], ["8", "899", "1 195", "8,9"]])
    slide(deck, "Interface : aider à douter",
          ["Trois catégories les plus probables, au lieu d'une seule réponse",
           "Avertissements : confiance < 0,7, CV qui n'est pas en anglais, CV lu en partie",
           "Correction par l'utilisateur, envoyée à /feedback",
           "Vu à l'essai : un développeur web est mal classé (classe informatique surtout réseau et support)"],
          notes="CV en français : DIGITAL-MEDIA 30 %. CV logiciel en anglais : ENGINEERING 60 %, informatique 25 %.")
    slide(deck, "Conteneurs et CI/CD",
          ["Image en plusieurs étapes, versions figées, utilisateur sans privilèges, modèle hors de l'image",
           "docker compose : MLflow, API, interface, moniteur, Prometheus, Grafana",
           "CI : tests, construction, test de /health et /predict, publication ghcr, déploiement",
           "Cible locale : mémoire du modèle et données sensibles"],
          notes="La CI teste l'image avec un modèle factice ; la qualité est vérifiée par la non-régression locale.")
    slide(deck, "Dérive : détection sur un nouveau vocabulaire",
          ["Seuils au 99e centile de fenêtres sans dérive ; détection dès 2 % de mots nouveaux"],
          image="task6/drift_scenario.png")
    slide(deck, "Réentraînement : champion contre challenger",
          ["Promotion seulement si pas de perte sur données propres et gain sur données dérivées",
           "Données nouvelles simulées : l'alias champion est ensuite revenu au modèle d'origine"],
          table=[["Macro-F1", "Test propre", "Test dérivé"], ["Champion", "0,741", "0,468"],
                 ["Challenger", "0,751", "0,663"]])
    slide(deck, "IA responsable",
          ["Aucun attribut protégé : l'équité n'est pas mesurable",
           "Texte jamais enregistré ; valeurs dérivées supprimées après 30 jours",
           "Loi tunisienne 2004-63, RGPD article 22, règlement IA : système à haut risque",
           "Suggestion de rangement, pas une évaluation de la personne"])
    slide(deck, "Bilan et perspectives",
          ["Comparer à une référence simple ; chercher le facteur limitant avant l'architecture",
           "Une modalité dérivée n'apporte pas d'information nouvelle",
           "Limites : un seul corpus, 512 tokens, dérive simulée, pas d'authentification",
           "Suite : vraie seconde modalité, abstention, audit de biais"])
    deck.save(ROOT / "SOUTENANCE.pptx")
    print(f"{len(deck.slides)} slides")


if __name__ == "__main__":
    main()
