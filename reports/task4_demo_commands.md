# Script de démonstration - Tâche 4 (5 à 10 minutes)

| Temps | À montrer | Commande |
|---|---|---|
| 0:00 | Architecture (rapport, figure) et modularité de `src/models` | |
| 1:30 | Changer de fusion par configuration | `model.fusion.name` dans `configs/params.yaml` |
| 2:30 | Lancer l'entraînement par le pipeline | `dvc repro -f train evaluate` |
| 4:30 | Interface MLflow : comparer les runs par `model_type` | `mlflow ui --backend-store-uri ./mlruns` |
| 6:30 | Test unitaire du modèle | `python -m pytest -q tests/test_model.py` |
| 7:30 | Résultats, modalité masquée, matrice de confusion | `reports/baseline_comparison.md`, `reports/plots/eval` |
| 8:30 | Limites et pistes pour la tâche 5 | |
