# Script de démonstration - Tâche 3 (5 à 10 minutes)

| Temps | À montrer | Commande |
|---|---|---|
| 0:00 | Problème, modalités, sources (rapport, section 1) | |
| 1:00 | Organisation du dépôt et `configs/params.yaml` | |
| 2:00 | Graphe du pipeline | `dvc dag` |
| 3:00 | Reconstruction des données | `dvc repro alignment tabular_features` |
| 5:00 | Rapport qualité | ouvrir `reports/data_quality_report.json` |
| 6:00 | Versionnement et remote | `dvc status`, `dvc push` |
| 7:00 | Tests, dont les fixtures corrompues | `python -m pytest -q tests/test_data_quality.py tests/test_tabular.py` |
| 8:00 | Intégration continue | onglet Actions du dépôt |
| 9:00 | Choix de fusion (tableau et section 4.1) | |
