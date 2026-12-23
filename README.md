# Assistant de présélection de candidatures (projet 6)

Classification de CV en 24 familles de métiers à partir de deux modalités : le texte du CV (DistilBERT) et 33 caractéristiques numériques (profil et similarité avec les métiers O*NET), combinées par une porte multimodale.

Outil d'orientation pédagogique : il ne doit pas servir à accepter ou refuser une candidature.

## Installation

```powershell
py -3.11 -m venv .venv
```

```powershell
.\.venv\Scripts\Activate.ps1
```

```powershell
pip install -r requirements.txt
```

## Données

Les fichiers bruts sont versionnés avec DVC :

```powershell
dvc pull
```

Sans accès à un remote, placez `Resume.csv` (jeu Kaggle « Resume Dataset ») dans `data/raw/kaggle/extracted/Resume/` et les quatre CSV O*NET (`occupation_data`, `software_skills`, `essential_skills`, `task_statements`) dans `data/raw/onet/`. Sources et licences : [data card](reports/data_card.md).

## Tout reconstruire

```powershell
dvc repro
```

Cette commande enchaîne ingestion, contrôles de qualité, prétraitement, découpage, caractéristiques, cache DistilBERT, entraînement, évaluation et comparaison des modèles. Sur CPU, l'extraction des représentations est l'étape la plus longue.

Étapes séparées :

```powershell
dvc repro train
```

```powershell
dvc repro evaluate
```

```powershell
dvc repro baselines
```

La préparation des données seule est aussi disponible avec `python -m src.pipeline.run_pipeline`.

## Consulter les expériences

```powershell
mlflow ui --backend-store-uri ./mlruns
```

Ouvrir http://127.0.0.1:5000, expérience `candidate_screening_task4_final`. Le tag `model_type` distingue `unimodal-texte`, `unimodal-tabulaire`, `fusion-simple-concat`, `fusion-simple-late` et `fusion-retenue`. `mlruns/` reste local ; le résumé versionné est [baseline_comparison.md](reports/baseline_comparison.md).

## Configuration

`configs/params.yaml` est la source unique. Exemples : `model.modalities`, `model.fusion.name` (`gated`, `concat`, `late`, `cross_attention`), `model.modality_dropout`, `model.encoders.text.unfreeze_last_n`, `training.*`.

## Tests

```powershell
python -m pytest -q
```

```powershell
ruff check src tests scripts --ignore LOG015,TRY004
```

```powershell
python scripts/run_fixture_pipeline.py
```

La dernière commande exécute tout le pipeline sur des CV synthétiques (celle qu'utilise l'intégration continue).

## Tâche 5 : évaluation, robustesse, explicabilité

```powershell
dvc repro select_model
```

Cette commande enchaîne l'optimisation Optuna (40 essais par modèle), l'évaluation sur 10 graines, la robustesse, les explications, la comparaison avec l'encodeur affiné et le choix du modèle final. Compter environ quatre heures sur CPU. Les résultats sont écrits dans `reports/task5/`.

## Organisation

```text
src/ingestion, validation, preprocessing, alignment   préparation des données
src/data          caractéristiques numériques, dataset, collate, augmentations
src/models        encodeurs, fusion, têtes
src/training      boucle d'entraînement et suivi MLflow
configs/          paramètres
reports/          rapports, métriques, figures
tests/            tests et fixtures synthétiques
```

## Livrables

- Tâche 1 : [cadrage et sources](reports/T1_cadrage_sources.md)
- Tâche 2 : [collecte des données](reports/T2_collecte.md)
- Tâche 3 : [rapport PDF](reports/TASK3_REPORT.pdf)
- Tâche 4 : [rapport PDF](reports/TASK4_REPORT.pdf)
- Tâche 5 : [rapport PDF](reports/TASK5_REPORT.pdf), [démonstration](reports/TASK5_DEMO_SCRIPT.md)
