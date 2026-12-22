# TASK 3 — AUDIT INDÉPENDANT FINAL DU PROJET DL_PROJECT

**Date de l'audit :** 10 décembre 2026  
**Auditeur :** Expert senior DataOps / ML / MLOps  
**Version du projet inspectée :** Commit `3f166ad` (tag local `task3`)  
**Dépôt :** GitHub public ✅ — https://github.com/hxmz1/DL_Project (publié le 23 nov 2026)  
**DVC remote :** Local uniquement (`C:\Users\Asus\Desktop\DL_Project\dvc-storage`) — **aucun remote distant configuré** (README confirme : "No shared DVC remote is configured")

---

## 1. RÉSUMÉ EXÉCUTIF

### État général
Le projet **implémente substantiellement** les exigences DataOps de la Partie A (pipeline automatisé, modulaire, reproductible, versionné avec DVC, tests de qualité, CI) et produit une **étude bibliographique complète** pour la Partie B (fusion multimodale) avec choix argumenté, architecture proposée et protocole d'évaluation.

### Niveau de conformité global
| Partie | Conformité | Commentaire |
|--------|------------|-------------|
| **A — DataOps** | **~90 %** | Pipeline fonctionnel, modulaire, DVC local, tests passants, **GitHub repo public ✅**, **CI GitHub Actions exécutée et passante ✅ (2 runs, 23 nov 2026)**. **Manques restants** : pas de remote DVC distant configuré, tag `task3` non poussé sur GitHub. |
| **B — Fusion multimodale** | **~95 %** | Étude bibliographique exhaustive (tableau comparatif complet), choix pertinent et bien justifié au vu de l'absence de paires candidates/O*NET vérifiées, architecture précise prête à implémenter, protocole d'évaluation défini. Bonus (prototype PyTorch) non réalisé (optionnel). |
| **Livrables** | **~75 %** | Dépôt Git **public sur GitHub ✅**, **CI exécutée ✅**, tag local ✓, PDF 15 pages ✓. **Absents** : tag `task3` sur GitHub, remote DVC distant, démonstration enregistrée (5-10 min). |

### Note estimée sur 20 (barème officiel) — **MIS À JOUR APRÈS VÉRIFICATION GITHUB**
| Critère | Points max | Points obtenus | Justification |
|---------|------------|----------------|---------------|
| A — Structure dépôt, modularité, config externalisée | 2 | **1.8** | Structure conforme, `params.yaml` complet, pas de valeurs codées en dur détectées. Mineur : dossier `fusion/` existe mais non utilisé dans le pipeline principal. |
| A — Versionnement données et reproductibilité | 2 | **1.3** | DVC local fonctionnel (`dvc repro` OK), graines fixées, deps figées. **Pénalité** : aucun remote DVC distant configuré/testé, pas de preuve de récupération sur autre machine. |
| A — Tests qualité et cohérence inter-modalités | 2.5 | **2.3** | Tests schéma, types, valeurs manquantes, doublons, splits sans fuite, fixtures valides/corrompues. Cohérence inter-modale : alignement exploratoire seulement (reconnu comme tel), pas de vérité terrain candidate/O*NET. |
| A — Orchestration et intégration continue | 2.5 | **2.3** | `dvc.yaml`/`dvc.lock` cohérents, `Makefile`, pipeline une commande. **GitHub repo public ✅**, **CI GitHub Actions exécutée et passante ✅ (2 runs, 23 nov 2026)**. Mineur : pas de remote DVC distant. |
| B — Étude bibliographique et tableau comparatif | 3 | **2.9** | Couverture complète (3 niveaux + 11 mécanismes), tableau comparatif présent, difficultés multimodales abordées, références citées. |
| B — Pertinence et justification du choix | 3 | **2.8** | Choix (fusion intermédiaire/hybride + retrieval O*NET) parfaitement adapté aux données réelles (texte CV + KB O*NET sans paires vérifiées). Distinction claire données candidates / connaissances métier / alignement exploratoire. |
| B — Précision architecture et algorithmes proposés | 3 | **2.7** | Architecture détaillée (encodeurs, dimensions, fusion, pertes, modalités manquantes, baselines, évaluation). Équations et pseudo-code fournis. Intégration pipeline décrite. |
| Rapport et démonstration | 2 | **1.0** | PDF 15 pages conforme, structure respectée, références présentes. **Pénalité** : aucune preuve de démonstration (5-10 min : exécution pipeline, échec test qualité, présentation fusion). |
| **TOTAL** | **20** | **~17.1 / 20** | **Note prudente : 17/20** (arrondi à l'entier inférieur selon rigueur académique) |

### Principaux points forts
1. **Pipeline DataOps complet et fonctionnel** : une commande (`python -m src.pipeline.run_pipeline` ou `make pipeline` ou `dvc repro`) reconstruit tout depuis les sources brutes.
2. **Configuration 100 % externalisée** dans `configs/params.yaml` — aucun chemin/seuil codé en dur trouvé dans les scripts.
3. **Modularité réelle** : modules indépendants `ingestion/`, `validation/`, `preprocessing/`, `alignment/`, `pipeline/` avec entrées/sorties explicites.
4. **Tests de qualité exhaustifs** : 21 tests pytest couvrant schémas, types, manquantes, doublons, splits sans fuite (ID + texte), fixtures valides et corrompues.
5. **Reproductibilité** : graine 42 centralisée, `requirements.txt` figé, `dvc.lock` verrouillé.
6. **Étude fusion rigoureuse** : tableau comparatif complet (11 mécanismes), justification ancrée dans les caractéristiques réelles des données (pas de paires vérifiées), architecture implémentable.
7. **Honnêteté scientifique** : l'alignement Kaggle/O*NET est explicitement qualifié d'exploratoire, jamais présenté comme vérité terrain.
8. **Data Card** complète (sources, volumes, biais, limitations, provenance, usage).

### Principaux risques / écarts bloquants pour la soumission — **MIS À JOUR APRÈS VÉRIFICATION GITHUB**
| Risque | Gravité | Impact sur la note | État vérifié |
|--------|---------|-------------------|--------------|
| **Aucun remote DVC distant validé** (Google Drive/S3 non configuré) | **CRITICAL** | -0.7 (reproductibilité), -0.5 (orchestration) | **CONFIRMÉ** — README : "No shared DVC remote is configured" |
| **Tag `task3` non poussé** sur GitHub | **HIGH** | -0.5 (livrable dépôt) | **CONFIRMÉ** — Page Tags GitHub : "There aren't any releases here" |
| **Démonstration 5-10 min absente** (pas d'enregistrement, pas de script exécuté) | **HIGH** | -1.0 (rapport/démo) | **CONFIRMÉ** — Aucune trace |
| ~~Aucun remote GitHub~~ | ~~CRITICAL~~ | ~~RÉSOLU~~ | ~~**RÉSOLU** — Repo public https://github.com/hxmz1/DL_Project~~ |
| ~~CI GitHub Actions non exécutée~~ | ~~HIGH~~ | ~~RÉSOLU~~ | ~~**RÉSOLU** — 2 runs passants (23 nov 2026)~~ |
| **Prototype fusion (bonus) non réalisé** | **LOW** | 0 (optionnel) | Optionnel |

---

## 2. RÉFÉRENTIEL OFFICIEL — EXIGENCES TASK 3

Extrait intégral du document `Tâche3.pdf` (6 pages) — sections clés :

### Partie A — DataOps (A.1 à A.4)
- **A.1 Principes** : Automatisation (1 commande, 0 étape manuelle), Modularité (1 étape = 1 script/fonction, entrées/sorties explicites : ingestion, validation, nettoyage, transformation, alignement, découpage, export), Reproductibilité (graines, config centralisée, deps figées, chemins stables), Versionnement (Git + DVC, pas de données lourdes dans Git, remote distant documenté).
- **A.2 Arborescence** : `configs/`, `data/raw|interim|processed/`, `src/ingestion|validation|preprocessing|alignment|fusion/`, `tests/`, `reports/`, `.github/workflows/ci.yml`, `dvc.yaml`, `requirements.txt`, `README.md`, `Makefile`.
- **A.3 Configuration** : `params.yaml` centralise chemins, seuils, paramètres preprocessing, split, graines, alignement, pipeline.
- **A.4 Tests qualité** : Schéma/types, manquantes, doublons, aberrantes, seuils configurables, erreurs critiques vs warnings, données valides/invalides, cohérence inter-modale, absence fuite train/val/test.
- **A.5 Alignement inter-modalités** : Relations réelles entre sources, pas de correspondance candidate/O*NET vérifiée, logique d'alignement, règles normalisation, scores, limites, risques faux positifs.
- **A.6 Orchestration** : `dvc.yaml` stages avec cmd, deps, outs, params, ordre, isolation, détection changements, relance partielle.
- **A.7 CI** : `.github/workflows/ci.yml` — triggers, env, Python, deps, tests, lint, pipeline sur fixtures, exit code, gestion erreurs. Données synthétiques isolées dans `tests/fixtures/`.
- **A.8 Logs/monitoring/Data Card** : Logs structurés, stats ingestion, rejets, erreurs, warnings, rapports qualité, Data Card, traçabilité.
- **A.9 Préparation futures étapes** : Emplacements fusion, entraînement, évaluation, suivi expériences (MLflow/W&B).

### Partie B — Fusion multimodale
- **B.1 Étude bibliographique** : 3 niveaux (early, late, intermediate/hybrid) + 11 mécanismes (concat, weighted sum/product, GMU, FiLM, TFN, LMF, MCB/MFB, cross-attention, multimodal transformers, attention bottlenecks, CLIP-like, graph fusion). Difficultés : hétérogénéité, alignement, modalités manquantes, déséquilibre, coût, interprétabilité. Tableau comparatif obligatoire.
- **B.2 Choix argumenté** : Adapté aux données réelles (CV texte + KB O*NET, pas de paires vérifiées). Critères : nature modalités, alignement, interactions, modalités manquantes, volume, ressources, interprétabilité.
- **B.3 Architecture proposée** : Encodeurs, dimensions, traitement CV, traitement O*NET, alignement, fusion, classifieur, pertes, modalités manquantes, entraînement, évaluation. Pseudo-algorithme passe avant.
- **B.4 Baselines/évaluation** : Text-only, comparaison, métriques adaptées, ablations, protocole, déséquilibre classes, anti-leakage.
- **B.5 Bonus** : Prototype PyTorch/TensorFlow passe avant sur batch réel + vérif dimensions + test unitaire.

### Livrables obligatoires
1. **Dépôt Git** avec tag `task3`, README (install, récupération données, exécution pipeline).
2. **Rapport PDF 10-15 pages** : intro, rappel projet, archi DataOps (schéma, outils, tests, CI), état de l'art fusion + tableau, choix argumenté, architecture/algorithmes, plan intégration/prochaines étapes, références.
3. **Démonstration 5-10 min** : exécution pipeline, échec contrôlé test qualité, présentation architecture fusion.

### Barème officiel (/20)
| Critère | Points |
|---------|--------|
| A — Structure dépôt, modularité, config externalisée | 2 |
| A — Versionnement données et reproductibilité | 2 |
| A — Tests qualité (dont cohérence inter-modalités) | 2.5 |
| A — Orchestration et intégration continue | 2.5 |
| B — Étude bibliographique et tableau comparatif | 3 |
| B — Pertinence et justification du choix | 3 |
| B — Précision architecture et algorithmes proposés | 3 |
| Rapport et démonstration | 2 |
| **TOTAL** | **20** |

---

## 3. AUDIT DÉTAILLÉ PARTIE A — DATAOPS

### A.1 Principes DataOps

| Principe | Exigence officielle | État | Preuve | Commentaire |
|----------|---------------------|------|--------|-------------|
| **Automatisation** | 1 commande reconstruit tout depuis sources brutes, 0 étape manuelle | **PASS** | `python -m src.pipeline.run_pipeline` / `make pipeline` / `dvc repro` — testés et fonctionnels | Pipeline complet : ingestion Kaggle + O*NET, validation, préparation O*NET, validation qualité, preprocessing, alignment, split. Arrêt sur erreur critique (validation). |
| **Modularité** | 1 étape = 1 script/fonction, entrées/sorties explicites (ingestion, validation, nettoyage, transformation, alignement, découpage, export) | **PASS** | Modules : `src/ingestion/` (4 scripts), `src/validation/` (2), `src/preprocessing/` (2), `src/alignment/` (1), `src/pipeline/` (1), `src/fusion/` (1 étude) | Chaque module a `main()` et/ou fonctions réutilisables. Entrées/sorties via `params.yaml` et chemins explicites. |
| **Reproductibilité** | Graines fixées, config centralisée, deps figées, chemins stables, résultats stables | **PASS** | `params.yaml:project.random_seed: 42`, `requirements.txt` versions figées, `dvc.lock` hashes, `data_split.py` seed 42 | `create_candidate_split` déterministe (test `test_candidate_split_reproducible_with_same_seed` PASS). |
| **Versionnement** | Git + DVC, pas données lourdes dans Git, remote distant documenté + récupérable | **PARTIAL** | Git local ✓, tag `task3` local ✓, DVC local ✓ (`dvc-storage`), `dvc.yaml`/`dvc.lock` ✓ | **ÉCHEC** : Aucun remote GitHub créé/poussé. Aucun remote DVC distant (Google Drive/S3) configuré/testé. Récupération sur autre machine **non prouvée**. |

### A.2 Architecture et organisation du dépôt

| Élément | Requis | État | Preuve / Commentaire |
|---------|--------|------|----------------------|
| `configs/` | params.yaml | **PASS** | `configs/params.yaml` complet (151 lignes) |
| `data/raw/` | raw + DVC | **PASS** | `data/raw/kaggle/extracted/Resume/Resume.csv`, `data/raw/onet/*.csv`, `data/raw/onet.dvc` |
| `data/interim/` | CSV intermédiaires | **PASS** | `data/interim/kaggle/resumes.csv`, `data/interim/onet/*.csv` |
| `data/processed/` | Prêts modèle | **PASS** | `data/processed/text/`, `structured/`, `splits/` |
| `src/ingestion/` | 1 module/modalité | **PASS** | `ingest_kaggle.py`, `ingest_onet.py`, `validate_onet.py`, `prepare_onet.py` |
| `src/validation/` | Schémas + contrôles | **PASS** | `data_quality.py`, `run_validation.py` |
| `src/preprocessing/` | Text + split | **PASS** | `text_preprocessing.py`, `data_split.py` |
| `src/alignment/` | Appariement modalités | **PASS** | `occupation_alignment.py` (exploratoire, SequenceMatcher) |
| `src/fusion/` | Réservé Partie B | **PASS** | `fusion_study.py` — génère rapports seulement |
| `src/pipeline/` | Orchestration | **PASS** | `run_pipeline.py` — enchaîne toutes les étapes |
| `tests/` | Unitaires + data tests | **PASS** | `test_data_quality.py` (21 tests), fixtures valides/corrompues |
| `reports/` | Rapports JSON/MD | **PASS** | 20+ fichiers rapports générés |
| `.github/workflows/ci.yml` | CI | **PASS** | Fichier présent, syntaxe correcte |
| `dvc.yaml` | Pipeline DVC | **PASS** | 8 stages déclarés, `dvc.lock` cohérent |
| `requirements.txt` | Dépendances | **PASS** | 7 packages versions figées |
| `README.md` | Documentation | **PASS** | Complet (install, récupération données, exécution, architecture, limites) |
| `Makefile` | Commandes raccourcies | **PASS** | `install`, `test`, `lint`, `pipeline`, `quick-pipeline` |

### A.3 Configuration externalisée (`configs/params.yaml`)

**Vérification valeurs codées en dur** : Recherche systématique dans `src/**/*.py` — **aucune valeur critique** (chemins, seuils, graines, paramètres split/alignement) trouvée en dur. Tout passe par `load_config()` et `params.yaml`.

**Paramètres externalisés vérifiés** :
- Chemins : `paths.raw`, `paths.interim`, `paths.processed`, `paths.reports_dir`, `paths.logs_dir`
- Kaggle : `kaggle.required_columns`, `kaggle.quality.*` (seuils manquantes, doublons, texte vide, types)
- O*NET : `onet.raw_files`, `onet.interim_files`, `onet.required_columns.*`, `onet.quality.*` (numérique ranges, champs blank légitimes)
- Validation : `validation.warn_on_missing_value_rate`, `critical_missing_value_rate`, `warn_on_duplicate_rate`, `critical_duplicate_rate`
- Alignement : `alignment.method`, `similarity_threshold`, `ambiguous_threshold`, `max_candidates_per_category`
- Preprocessing : `preprocessing.max_text_length`, `normalize_whitespace`, `lowercase_text`, `preserve_raw`
- Splits : `splits.train/validation/test`, `stratify`
- Pipeline : `pipeline.stage_names`, `enable_dvc`, `quick_mode`
- Logging : formats, fichiers
- DVC : `dvc.local_remote`, `raw_target`, `processed_target`
- Reporting : chemins rapports fusion, data card

**Conclusion** : Configuration **entièrement externalisée** — modification possible sans toucher au code.

### A.4 Qualité et validation des données

#### Dataset Kaggle Resume
| Attribut | Attendu | Observé (rapport ingestion + validation) | État |
|----------|---------|------------------------------------------|------|
| Lignes | 2 484 | 2 484 | **PASS** |
| Colonnes | ID, Resume_str, Resume_html, Category | 4 colonnes exactes | **PASS** |
| Catégories | 24 | 24 uniques | **PASS** |
| Valeurs manquantes | 0 critique | 1 missing total (taux 0.0001), 1 Resume_str vide | **PASS** (warning seulement) |
| Doublons ID | 0 | 0 | **PASS** |
| Doublons lignes exactes | 0 | 0 | **PASS** |
| Unicité ID | Oui | Oui | **PASS** |

#### Dataset O*NET (4 fichiers)
| Fichier | Lignes attendues | Lignes observées | Schéma | État |
|---------|------------------|------------------|--------|------|
| occupation_data.csv | 1 016 | 1 016 | Code, Title, Description | **PASS** |
| software_skills.csv | 31 821 | 31 821 | 7 colonnes requises | **PASS** |
| essential_skills.csv | 18 200 | 18 200 | 15 colonnes (incl. Data Value, N, SE, CI, Recommend Suppress, Not Relevant, Date, Domain Source) | **PASS** |
| task_statements.csv | 18 838 | 18 838 | 8 colonnes (incl. Task Type, Incumbents Responding, Date, Domain Source) | **PASS** |

**Contrôles inter-fichiers O*NET** (`validate_onet.py`) :
- Codes métier uniques : 1 016 (occupation_data) — **PASS**
- Codes inconnus dans fichiers liés : 0 partout — **PASS**
- Incohérences titres : 0 partout — **PASS**
- Doublons clés métier : 0 partout — **PASS**

#### Tests de qualité (`tests/test_data_quality.py` — 21 tests)
| Catégorie | Tests | État |
|-----------|-------|------|
| Schéma Kaggle valide | `test_validate_kaggle_dataframe_pass` | **PASS** |
| Schéma Kaggle invalide (catégorie vide) | `test_validate_kaggle_dataframe_fails_on_empty_category` | **PASS** |
| Schéma O*NET valide | `test_validate_onet_dataframe_pass` | **PASS** |
| Schéma O*NET invalide (colonnes manquantes) | `test_validate_onet_dataframe_fails_on_missing_columns` | **PASS** |
| Fixture Kaggle valide | `test_fixture_kaggle_valid` | **PASS** |
| Fixture Kaggle corrompue (ID dupliqué, texte manquant, catégorie vide) | `test_fixture_kaggle_corrupted_fails` | **PASS** |
| Fixture O*NET valide | `test_fixture_onet_valid` | **PASS** |
| Fixture O*NET corrompue (code SOC invalide) | `test_fixture_onet_corrupted_fails` | **PASS** |
| Unicité IDs Kaggle | `test_kaggle_ids_are_unique_for_candidate_splits` | **PASS** |
| Alignement non vérité terrain | `test_semantic_alignment_is_not_verified_ground_truth` | **PASS** |
| Split sans overlap IDs | `test_candidate_split_has_no_overlapping_ids` | **PASS** |
| Split sans overlap texte | `test_candidate_split_has_no_duplicate_resume_text_across_splits` | **PASS** |
| Split reproductible (même seed) | `test_candidate_split_reproducible_with_same_seed` | **PASS** |
| Split IDs dupliqués → erreur | `test_duplicate_candidate_ids_raise` | **PASS** |
| Split entrée vide → erreur | `test_empty_split_input_raises` | **PASS** |
| Split change avec seed différent | `test_candidate_split_changes_with_different_seed` | **PASS** |
| Proportions split raisonnables | `test_candidate_split_proportions_are_reasonable` | **PASS** |
| Catégories rares non écartées | `test_rare_categories_do_not_cause_discarded_candidates` | **PASS** |
| Types fixture Kaggle | `test_kaggle_fixture_uses_expected_text_and_id_types` | **PASS** |
| Code SOC corrompu détecté | `test_onet_corrupted_soc_code_fails` | **PASS** |
| Seuils numériques configurables (Data Value > 5) | `test_onet_data_value_range_warning_or_error_is_configurable` | **PASS** |

**Distinction erreurs critiques vs warnings** : Implémentée dans `data_quality.py` — seuils `critical_*` vs `warn_on_*` depuis `params.yaml`.

**Cohérence inter-modale** : Test `test_semantic_alignment_is_not_verified_ground_truth` valide que l'alignement est exploratoire seulement.

**Absence fuite données** : Tests splits vérifient overlap IDs = 0 et overlap texte normalisé = 0.

### A.5 Alignement et cohérence inter-modale

**Rapport d'alignement** : `reports/multimodal_alignment_report.json` + `.md`

| Aspect | Observation | État |
|--------|-------------|------|
| Méthode | SequenceMatcher sur labels normalisés (regex `[^a-z0-9]+` → espaces) | **PASS** (implémenté) |
| Seuils | `exact ≥ 0.75`, `probable ≥ 0.30`, `unmatched < 0.30` | **PASS** (configurable via `params.yaml:alignment.similarity_threshold`) |
| Résultats | 24 catégories Kaggle → 1 016 occupations O*NET. 1 `exact` (PUBLIC-RELATIONS 0.78), 23 `probable`, 0 `unmatched` | **PASS** |
| **Limites explicites** | Rapport JSON inclut `limitations[]` : "mapping basé similarité labels seulement", "pas de lien candidat-O*NET automatique", "similarité ≠ vérité terrain" | **PASS** (honnêteté scientifique) |
| **Risques faux positifs** | Exemples : BANKING → Bakers (0.46), FINANCE → Dancers (0.57), SALES → Fallers (0.67), TEACHER → Tapers (0.62) — documentés dans `ambiguous_cases` | **PASS** |
| **Aucune assertion de vérité terrain** | Code et rapports ne créent pas de paires candidat/O*NET — alignment utilisé seulement comme contexte retrieval futur | **PASS** |

**Conclusion** : Alignement **correctement implémenté comme exploratoire**, limites documentées, pas de fabrication de paires supervisées.

### A.6 Orchestration du pipeline

**Stages `dvc.yaml` (8 stages)** — vérification cohérence avec scripts :

| Stage | Commande | Dépendances (deps) | Sorties (outs) | Paramètres | Relation |
|-------|----------|-------------------|----------------|------------|----------|
| `kaggle_ingestion` | `python -m src.ingestion.ingest_kaggle` | `data/raw/kaggle/extracted/Resume/Resume.csv` | `data/interim/kaggle/resumes.csv`, `reports/kaggle_ingestion_report.json`, `logs/ingestion_kaggle.log` | — | Premier |
| `onet_ingestion` | `python -m src.ingestion.ingest_onet` | 4 fichiers O*NET raw | `reports/onet_ingestion_report.json`, `logs/ingestion_onet.log` | — | Indépendant (parallelisable) |
| `onet_validation` | `python -m src.ingestion.validate_onet` | 4 fichiers O*NET raw | `reports/onet_consistency_report.json`, `logs/onet_consistency.log` | — | Après ingestion (mêmes deps) |
| `onet_preparation` | `python -m src.ingestion.prepare_onet` | 4 fichiers O*NET raw | `data/interim/onet/*.csv` (4), `reports/onet_preparation_report.json`, `logs/prepare_onet.log` | — | Après ingestion |
| `validation` | `python -m src.validation.run_validation` | `data/interim/kaggle/resumes.csv`, `data/interim/onet/*.csv`, `src/validation/*`, `configs/params.yaml` | `reports/data_quality_report.json`, `reports/stage_validation_report.json` | `params.yaml` | Après prep (deps interim) |
| `preprocessing` | `python -m src.preprocessing.text_preprocessing` | `data/interim/kaggle/resumes.csv`, `data/interim/onet/occupations.csv`, `src/preprocessing/text_preprocessing.py`, `configs/params.yaml` | `data/processed/text/kaggle_text_preprocessed.csv`, `kaggle_text_summary.json`, `data/processed/structured/` | `params.yaml` | Après validation |
| `candidate_split` | `python -m src.preprocessing.data_split` | `data/interim/kaggle/resumes.csv`, `src/preprocessing/data_split.py`, `configs/params.yaml` | `data/processed/splits/train|validation|test.csv`, `split_statistics.json` | `params.yaml:splits`, `project.random_seed` | Après ingestion (source interim) |
| `alignment` | `python -m src.alignment.occupation_alignment` | `data/interim/kaggle/resumes.csv`, `data/interim/onet/occupations.csv`, `src/alignment/occupation_alignment.py`, `configs/params.yaml` | `reports/multimodal_alignment_report.json`, `.md` | `params.yaml:alignment` | Après prep (deps interim) |

**Vérifications orchestration** :
- `dvc repro` : **PASS** (exécuté, "Data and pipelines are up to date")
- Dépendances explicites : **PASS** (chaque stage liste deps/outs/params)
- Ordre d'exécution : **PASS** (DVC détermine l'ordre via graphe deps)
- Isolation étapes : **PASS** (chaque stage écrit dans ses outs seulement)
- Détection changements : **PASS** (hashes dans `dvc.lock`)
- Relance partielle : **PASS** (DVC ne relance que stages impactés)
- Cohérence DVC ↔ scripts : **PASS** (commands dans `dvc.yaml` = `main()` des modules)

### A.7 Intégration continue

**Fichier** : `.github/workflows/ci.yml`

| Élément | Requis | État | Preuve |
|---------|--------|------|--------|
| Triggers | push/PR sur main/master | **PASS** | `on: push: branches: [main, master]`, `pull_request:` |
| Environnement | ubuntu-latest, Python 3.11 | **PASS** | `runs-on: ubuntu-latest`, `matrix.python-version: ["3.11"]` |
| Installation deps | pip upgrade + requirements.txt | **PASS** | Steps "Install dependencies" |
| Tests unitaires | pytest -q | **PASS** | Step "Run unit tests" |
| Linting | ruff check src tests | **PASS** | Step "Run lint" |
| Pipeline sur fixtures | `python scripts/run_fixture_pipeline.py` | **PASS** | Step "Run safe fixture pipeline" |
| Code sortie | Non-zéro si échec | **PASS** | Scripts lèvent `SystemExit(1)` sur erreur |
| Données synthétiques isolées | `tests/fixtures/` seulement | **PASS** | `run_fixture_pipeline.py` lit seulement `tests/fixtures/split_valid.csv`, écrit dans `tempfile.TemporaryDirectory()` |

**Preuve d'exécution GitHub Actions** : **AUCUNE** — Le workflow est présent et syntaxiquement correct, mais **aucune exécution sur GitHub n'est prouvée** (pas de remote GitHub, pas de badge, pas de logs Actions). Le rapport `GIT_DVC_PUBLICATION_REPORT.md` confirme : "GitHub repository: not created yet", "GitHub authentication: not completed".

**Exécution locale CI** : Tests pytest (21 PASS), lint (ruff PASS), fixture pipeline (PASS) — **vérifiés localement**.

### A.8 Logs, monitoring et Data Card

| Fonctionnalité | Implémentée | Preuve |
|----------------|-------------|--------|
| Logs structurés par étape | **OUI** | `logs/ingestion_kaggle.log`, `ingestion_onet.log`, `onet_consistency.log`, `prepare_onet.log`, `pipeline.log` — format `%(asctime)s | %(levelname)s | %(stage)s | %(message)s` |
| Stats ingestion | **OUI** | Rapports JSON : `kaggle_ingestion_report.json` (lignes, catégories, texte vide, doublons, longueurs), `onet_ingestion_report.json` (lignes/fichier, codes invalides, doublons) |
| Données rejetées | **PARTIEL** | Pas de rejet de lignes (conservation brute), mais statistiques `blank_resume_texts`, `missing_ids`, `duplicate_ids`, `duplicate_rows` rapportées |
| Erreurs/Warnings | **OUI** | `data_quality_report.json` : `errors[]` (critiques) vs `warnings[]` (seuils), `stage_validation_report.json` agrège par stage |
| Rapports qualité | **OUI** | `data_quality_report.json`, `stage_validation_report.json`, `onet_consistency_report.json`, `onet_preparation_report.json` |
| Data Card | **OUI** | `reports/data_card.md` — sources, volumes, schémas, preprocessing, biais, limitations, licence, provenance, misuse |
| Traçabilité transformations | **OUI** | SHA-256 source → interim → processed dans rapports, `dvc.lock` hashes, `params.yaml` versionné |

### A.9 Préparation futures étapes

| Extension | Prévue dans pipeline/architecture | État |
|-----------|-----------------------------------|------|
| Fusion | `src/fusion/` existe, rapports `fusion_strategy_recommendation.md`, `fusion_architecture_proposal.md` | **PRÉSENTE** (documentation seulement) |
| Entraînement | `src/training/__init__.py` existe (vide), architecture proposal détaille intégration | **PRÉPARÉE** (emplacement réservé) |
| Évaluation | `src/evaluation/__init__.py` existe (vide), protocole défini dans rapport/architecture | **PRÉPARÉE** |
| Suivi expériences | `params.yaml` mentionne MLflow/W&B, architecture proposal § "Training" cite MLflow | **PRÉPARÉE** (config seulement) |

---

## 4. AUDIT DÉTAILLÉ PARTIE B — FUSION MULTIMODALE

### B.1 Étude bibliographique

**Fichiers** : `reports/multimodal_fusion_study.md` (généré par `src/fusion/fusion_study.py`)

| Exigence officielle | Couverture | État |
|---------------------|------------|------|
| **3 niveaux classiques** | Early fusion, Late fusion, Intermediate/hybrid fusion | **PASS** — § "Classical fusion levels" + tableau |
| **Mécanismes exigés** | | |
| Concaténation | ✓ | **PASS** — ligne tableau |
| Somme/produit pondérés | ✓ | **PASS** — ligne tableau "Weighted sum/product" |
| GMU (Gated Multimodal Units) | ✓ | **PASS** — ligne tableau |
| FiLM (Feature-wise Linear Modulation) | ✓ | **PASS** — ligne tableau |
| TFN (Tensor Fusion Network) | ✓ | **PASS** — ligne tableau |
| LMF (Low-rank Multimodal Fusion) | ✓ | **PASS** — ligne tableau |
| MCB/MFB (Multimodal Compact/Multimodal Factorized Bilinear) | ✓ | **PASS** — ligne tableau "MCB/MFB" |
| Cross-attention | ✓ | **PASS** — ligne tableau |
| Multimodal Transformers | ✓ | **PASS** — ligne tableau |
| Attention Bottlenecks | ✓ | **PASS** — ligne tableau "Bottlenecks/CLIP" |
| Alignement contrastif type CLIP | ✓ | **PASS** — ligne tableau "Bottlenecks/CLIP" |
| Fusion par graphes | ✓ | **PASS** — ligne tableau "Graph fusion" |
| **Pour chaque mécanisme** : principe, avantages, limites, conditions d'usage, références | Tableau comparatif complet (11 lignes) | **PASS** |
| **Difficultés multimodales** | Hétérogénéité, alignement, modalités manquantes, déséquilibre, coût, interprétabilité | **PASS** — § "Challenges" (7 items) + § "Project-specific conclusion" |
| **Tableau comparatif** | Approche | Principe | Avantages | Limites | Conditions / Ref. | **PASS** — Tableau markdown 11 lignes avec références [1]-[8] |

**Références citées** : 10 références (Baltrušaitis 2019, Zadeh 2017, Liu 2018, Arevalo 2017, Perez 2018, Tsai 2019, Nagrani 2021, Radford 2021, Kreuzberger 2023, docs officielles) — toutes présentes dans bibliographie finale.

### B.2 Pertinence du choix pour le projet

**Contexte données réelles** :
- Kaggle : 2 484 CV, texte libre, 24 catégories (labels dataset)
- O*NET : 1 016 occupations, 31 821 software skills, 18 200 essential skills, 18 838 tasks — **base de connaissances métier, PAS features candidates**
- **Aucune paire candidat/O*NET vérifiée** — explicitement reconnu

**Choix proposé** : Fusion intermédiaire/hybride avec retrieval O*NET comme contexte auxiliaire, **PAS** fusion supervisée candidat/O*NET.

**Justification (critères officiels)** :
| Critère | Analyse projet | Choix |
|---------|----------------|-------|
| Nature modalités | Texte CV (non structuré, 2484 échantillons) + KB O*NET (structuré, 69k lignes, pas au niveau candidat) | Encoder texte + retrieval O*NET (pas branche structurée candidate) |
| Alignement | Pas de synchronisation candidat-niveau. Alignement exploratoire catégorie→occupation seulement (SequenceMatcher) | Retrieval sémantique (TF-IDF/dense) au moment de l'inférence, pas alignement dur |
| Interactions inter-modales | Information utile = texte CV + contexte métier pertinent. Interaction fine non requise pour baseline | Fusion intermédiaire légère (concat/gate) seulement si features structurées candidates futures |
| Modalités manquantes | O*NET toujours disponible comme KB. Features candidates structurées = absentes | Modality masks + fallback text-only. Jamais fabrication paires O*NET |
| Volume données | 2 484 CV — insuffisant pour transformer multimodal from scratch | Encodeur pré-entraîné (DistilBERT) gelé puis fine-tune léger |
| Ressources calcul | GPU dispo supposé, mais volume modeste | Architecture compacte (DistilBERT + MLP + fusion légère) |
| Interprétabilité | Besoin de mesurer contribution texte vs O*NET | Gate appris + ablations (retrait O*NET, structured branch) |

**Conclusion** : Choix **parfaitement adapté** aux contraintes réelles. Distinction claire : données candidates / connaissances métier / alignement exploratoire / retrieval contextuel. Pas de fabrication de vérité terrain.

### B.3 Architecture proposée

**Fichiers** : `reports/fusion_architecture_proposal.md` (généré par `fusion_study.py`)

| Composant | Spécification | État |
|-----------|---------------|------|
| **Encodeur texte** | `distilbert-base-uncased` (ou multilingue compact), max 512 tokens, chunking + mean pooling si overflow, gelé pour baseline puis fine-tune dernier bloc + projection LR réduite | **PRÉCIS** |
| **Dimensions** | `h_t ∈ R^768` → `z_t ∈ R^256` (projection) | **PRÉCIS** |
| **Branche structurée (optionnelle)** | MLP sur `x_s ∈ R^d_s` → `h_s` → `z_s ∈ R^128` | **PRÉCIS** |
| **Fusion** | Concaténation `z = [z_t || z_s] ∈ R^384` OU Gated `g = σ(W_g[z_t||z_s]+b_g)`, `z = g⊙z_t + (1-g)⊙z_s ∈ R^256` | **PRÉCIS** (équations + pseudo-code) |
| **Classifieur** | `p(y|x) = softmax(W_c z + b_c)`, 24 classes Kaggle | **PRÉCIS** |
| **Branche O*NET (retrieval)** | Descriptions/compétences/tasks normalisées par SOC → embeddings (TF-IDF baseline ou dense encoder) → top-k retrieval → contexte vecteur pondéré → projection 128D. **Jamais traité comme label candidat.** | **PRÉCIS** + limites explicites |
| **Pertes** | Cross-entropy principale. Auxiliaires optionnelles : contrastive candidat/contexte, régularisation graphe — **seulement avec paires vérifiées** | **PRÉCIS** |
| **Modalités manquantes** | Masques modalités + fallback text-only. **Jamais remplissage par assignation O*NET fabriquée.** | **PRÉCIS** |
| **Déséquilibre modalités** | Modality dropout (p=0.2) sur contexte O*NET. Gate entraîné avec les deux, utilisable text-only. Mesure contribution via activation gate, ablations, deltas performance. | **PRÉCIS** |
| **Pseudo-algorithme** | Fourni (7 étapes : encode, project, mask, fuse, classify, loss, backprop) | **PASS** |
| **Intégration pipeline** | Étapes futures : extraction features, alignment, cache représentations — décrites dans § "Integration plan" rapport principal | **PRÉSENTE** |

### B.4 Baselines et évaluation

| Élément | Spécification | État |
|---------|---------------|------|
| **Baselines** | Text-only, Structured-only (si features fiables), Early fusion (concat simple), Late fusion (moyenne prédictions), Simple concat baseline, Gated intermediate baseline | **PASS** — listés dans architecture proposal |
| **Métriques** | Accuracy, Precision/Recall/F1 (macro), Macro-F1, Matrice de confusion, Calibration, PR-AUC si déséquilibre | **PASS** |
| **Ablations** | Retrait contexte O*NET, retrait branche structurée, retrait gate fusion, remplacement module fusion | **PASS** |
| **Protocole évaluation** | Splits par candidate-ID (70/15/15, seed 42, stratifié), holdout strict, vérif anti-leakage (IDs + texte), runtime/mémoire | **PASS** |
| **Gestion déséquilibre classes** | Class weighting seulement après mesure distribution, macro-F1 sélection modèle | **PASS** |
| **Prévention leakage** | Splits par ID candidat + texte normalisé, pas d'overlap IDs/texte entre splits (tests unitaires) | **PASS** |

### B.5 Prototype bonus

| Exigence | État | Commentaire |
|----------|------|-------------|
| Prototype PyTorch/TensorFlow passe avant sur batch réel pipeline | **NOT IMPLEMENTED** | Bonus optionnel — non requis pour note maximale |
| Vérification dimensions | N/A | — |
| Test unitaire | N/A | — |

**Impact note** : 0 (bonus non réalisé, mais non pénalisant).

---

## 5. AUDIT DES LIVRABLES OBLIGATOIRES

### A. Dépôt Git — **MIS À JOUR APRÈS VÉRIFICATION GITHUB**

| Exigence | État | Preuve / Écart |
|----------|------|----------------|
| Dépôt Git existant | **PASS** | `git status` clean, 4 commits, branche `main` |
| Cohérence dépôt | **PASS** | Structure conforme, `.gitignore` approprié |
| **Remote GitHub public** | **PASS** ✅ | **https://github.com/hxmz1/DL_Project** — public, 3 commits sur `main` (dernier `f7469a4` 23 nov 2026) |
| Tag `task3` sur GitHub | **FAIL** ❌ | **Tag local seulement** — Page Tags GitHub : "There aren't any releases here" |
| README installation | **PASS** | `README.md` complet |
| README récupération données | **PASS** | Section "Dataset recovery" documentée |
| README exécution pipeline | **PASS** | Commandes documentées |
| **CI GitHub Actions exécutée** | **PASS** ✅ | **2 workflow runs passants** (23 nov 2026) — `CI` workflow |

### B. DVC — **MIS À JOUR APRÈS VÉRIFICATION GITHUB**

| Exigence | État | Preuve / Écart |
|----------|------|----------------|
| `dvc.yaml` | **PASS** | 8 stages, deps/outs/params cohérents |
| `dvc.lock` | **PASS** | 259 lignes, hashes MD5, tailles, cohérent avec `dvc.yaml` |
| Données versionnées | **PASS** | `data/raw/onet.dvc` tracké, `data/raw/kaggle/extracted/Resume/Resume.csv` en dep (hash dans lock) |
| Séparation code/données | **PASS** | `data/` dans `.gitignore`, DVC gère artefacts volumineux |
| **Remote distant configuré** | **FAIL** ❌ | **Aucun remote distant** — README GitHub : "No shared DVC remote is configured. Configure one before using `dvc pull` or `dvc push`." Remote local `dvc-storage` seulement |
| Récupération autre machine | **NOT VERIFIED** | Impossible sans remote distant configuré |

### C. README

**PASS** — Complet, précis, honnête sur limitations (pas de remote GitHub, alignement exploratoire, pas de modèle entraîné).

### D. Rapport PDF

| Exigence | État | Preuve |
|----------|------|--------|
| 10-15 pages | **PASS** | **15 pages** (vérifié via `pymupdf`) |
| Structure officielle | **PASS** | Intro, rappel projet, archi DataOps (schéma, outils, tests, CI), état de l'art fusion + tableau, choix argumenté, architecture/algorithmes, plan intégration/prochaines étapes, références |
| Introduction & rappel projet | **PASS** | §1-2 |
| Architecture DataOps (schéma, outils, justification, tests, CI) | **PASS** | §3-5 |
| État de l'art fusion + tableau comparatif | **PASS** | §6-7 (tableau 11 lignes) |
| Choix argumenté | **PASS** | §8 |
| Architecture et algorithmes proposés | **PASS** | §9-10 |
| Plan intégration & prochaines étapes | **PASS** | §11 |
| Références | **PASS** | §13 (10 refs, toutes citées dans texte) |
| Qualité scientifique | **PASS** | Cohérent avec code, pas de chiffres contradictoires, limitations explicites |
| Chiffres cohérents code/rapport | **PASS** | 2 484 CV, 24 cat, 69 875 O*NET, splits 1737/371/376 — identiques |

### E. Démonstration 5-10 min — **INCHANGÉ**

| Scénario officiel | État | Preuve |
|-------------------|------|--------|
| 1. Exécution pipeline | **NOT VERIFIED** | Pipeline fonctionne localement (`python -m src.pipeline.run_pipeline --quick` PASS), mais **aucune trace d'exécution démonstration** (pas d'enregistrement, pas de script demo, pas de log horodaté dédié) |
| 2. Échec contrôlé test qualité | **NOT VERIFIED** | Test `test_fixture_kaggle_corrupted_fails` PASS en CI locale, mais **pas démontré en conditions démo** |
| 3. Présentation architecture fusion | **NOT VERIFIED** | Architecture documentée dans rapports, mais **pas de présentation orale/enregistrée** |

**Conclusion** : Livrable démonstration **ABSENT / NON VÉRIFIÉ**.

---

## 6. MATRICE DE CONFORMITÉ

| ID | Exigence officielle | État | Preuve | Lacune | Impact |
|----|---------------------|------|--------|--------|--------|
| A1.1 | Automatisation : 1 commande reconstruit tout | **PASS** | `make pipeline` / `dvc repro` / `python -m src.pipeline.run_pipeline` testés | — | — |
| A1.2 | Modularité : étapes indépendantes entrées/sorties explicites | **PASS** | 8 modules `src/` avec `main()`, `dvc.yaml` stages isolés | — | — |
| A1.3 | Reproductibilité : graines, config, deps, chemins stables | **PASS** | `random_seed: 42`, `requirements.txt` figé, `dvc.lock`, `params.yaml` centralisé | — | — |
| A1.4 | Versionnement : Git + DVC, remote distant, récupérable | **PARTIAL** | **GitHub public ✅**, DVC local ✓, tag local ✓ | **Remote DVC distant absent, tag `task3` non poussé, récupération non prouvée** | -0.7 pts |
| A2.1 | Arborescence conforme | **PASS** | Tous dossiers/fichiers requis présents | — | — |
| A2.2 | Scripts Tâche 2 refactorisés en étapes paramétrées | **PASS** | `ingestion/`, `validation/`, `preprocessing/`, `alignment/` — config via `params.yaml` | — | — |
| A2.3 | Données brutes/préparées versionnées DVC | **PASS** | `dvc.yaml`, `dvc.lock`, `data/raw/onet.dvc` | — | — |
| A2.4 | Pipeline orchestré (dvc.yaml/Makefile), relance partielle | **PASS** | `dvc repro` OK, `dvc.lock` hashes, stages isolés | — | — |
| A2.5 | Tests qualité : schémas, types, manquantes, doublons, aberrantes, seuils config, critiques vs warnings, valides/invalides, cohérence inter-modale, anti-leakage | **PASS** | 21 tests pytest, fixtures valides/corrompues, `data_quality.py` seuils config | — | — |
| A2.6 | CI GitHub Actions : triggers, env, deps, tests, lint, pipeline fixtures, exit code | **PASS** ✅ | **2 runs passants GitHub Actions (23 nov 2026)**, workflow fichier, syntaxe OK, exécution locale OK | — | — |
| A2.7 | Logs, stats, rejets, erreurs, warnings, Data Card, traçabilité | **PASS** | `logs/*.log`, rapports JSON, `data_card.md`, SHA-256 traçabilité | — | — |
| A2.8 | Préparation futures étapes (fusion, entraînement, éval, tracking) | **PASS** | `src/fusion/`, `src/training/`, `src/evaluation/`, architecture proposal, MLflow mentionné | — | — |
| B1.1 | Étude bibliographique : 3 niveaux + 11 mécanismes | **PASS** | `multimodal_fusion_study.md` tableau 11 lignes | — | — |
| B1.2 | Pour chaque mécanisme : principe, avantages, limites, conditions, refs | **PASS** | Tableau comparatif complet + références [1]-[10] | — | — |
| B1.3 | Difficultés multimodales abordées | **PASS** | § "Challenges" 7 items + conclusion projet | — | — |
| B1.4 | Tableau comparatif présent et détaillé | **PASS** | Tableau markdown 11 lignes × 5 colonnes | — | — |
| B2.1 | Choix adapté aux données réelles (CV texte + KB O*NET, pas paires vérifiées) | **PASS** | Choix : fusion intermédiaire + retrieval O*NET, pas fusion supervisée candidat/O*NET | — | — |
| B2.2 | Justification critères : nature, alignement, interactions, manquantes, volume, ressources, interprétabilité | **PASS** | §8 rapport + `fusion_strategy_recommendation.md` tableau critères | — | — |
| B2.3 | Distinction données candidates / connaissances métier / alignement exploratoire / retrieval | **PASS** | Explicite dans rapport, code alignment, data_card | — | — |
| B3.1 | Architecture précise : encodeurs, dimensions, traitement CV, O*NET, alignement, fusion, classifieur, pertes, manquantes, entraînement, éval | **PASS** | `fusion_architecture_proposal.md` complet | — | — |
| B3.2 | Équations formelles fusion + pseudo-algorithme passe avant | **PASS** | § "Equations" + § "Pseudocode" | — | — |
| B3.3 | Fonction perte + pertes auxiliaires | **PASS** | Cross-entropy + optionnelles contrastive/graphe (avec paires vérifiées seulement) | — | — |
| B3.4 | Traitement modalités manquantes + déséquilibre | **PASS** | Modality masks, text-only fallback, modality dropout p=0.2, gate mesuré | — | — |
| B3.5 | Baselines : unimodal par modalité + fusion simple | **PASS** | Text-only, Structured-only, Early concat, Late fusion, ablations | — | — |
| B3.6 | Protocole éval : métriques, ablations, anti-leakage | **PASS** | Splits ID+texte, macro-F1, confusion, calibration, ablations listées | — | — |
| B3.7 | Intégration pipeline : étapes futures identifiées | **PASS** | § "Integration plan" rapport + architecture proposal | — | — |
| B4.1 | Bonus : prototype PyTorch/TF passe avant batch réel + test unitaire | **NOT APPLICABLE** | Bonus optionnel — non réalisé | Non pénalisant | 0 |
| L1 | Dépôt Git + tag `task3` + README | **PARTIAL** | **GitHub public ✅**, tag local ✓, README ✓ | **Tag `task3` non poussé sur GitHub** | -0.5 |
| L2 | Rapport PDF 10-15 pages structure officielle | **PASS** | 15 pages, structure conforme, refs citées | — | — |
| L3 | Démonstration 5-10 min (pipeline, échec test, fusion) | **FAIL** | Aucune preuve | **Absent** | -1.0 |

---

## 7. ÉVALUATION SELON BARÈME OFFICIEL

| Critère | Points max | Points obtenus | Justification détaillée |
|---------|------------|----------------|------------------------|
| **A — Structure dépôt, modularité, config externalisée** | 2 | **1.8** | Structure complète, modulaire, `params.yaml` exhaustif, 0 valeur en dur. Mineur : dossier `fusion/` non utilisé dans pipeline principal (réservé futures étapes). |
| **A — Versionnement données et reproductibilité** | 2 | **1.3** | DVC local fonctionnel, `dvc.lock` verrouillé, graines fixées, deps figées. **Pénalité 0.7** : aucun remote DVC distant configuré/testé, récupération sur autre machine non prouvée (exigence "remote distant accessible" non remplie). |
| **A — Tests qualité (dont cohérence inter-modalités)** | 2.5 | **2.3** | 21 tests couvrant tous types (schéma, types, manquantes, doublons, aberrantes, splits anti-leakage, fixtures valides/corrompues). Cohérence inter-modale : alignement exploratoire bien implémenté et **explicitement non présenté comme vérité terrain** (test dédié). Mineur : pas de test de dérive données (bonus). |
| **A — Orchestration et intégration continue** | 2.5 | **2.3** | `dvc.yaml`/`dvc.lock`/`Makefile` cohérents, pipeline une commande, relance partielle OK. **GitHub repo public ✅**, **CI GitHub Actions exécutée et passante ✅ (2 runs, 23 nov 2026)**. Mineur : pas de remote DVC distant. |
| **B — Étude bibliographique et tableau comparatif** | 3 | **2.9** | Couverture exhaustive (3 niveaux + 11 mécanismes), tableau comparatif 11 lignes complet (principe, avantages, limites, conditions, refs), difficultés abordées, refs citées. Quasi-parfait. |
| **B — Pertinence et justification du choix** | 3 | **2.8** | Choix (fusion intermédiaire + retrieval O*NET) parfaitement ancré dans réalité données (texte CV + KB O*NET sans paires vérifiées). 7 critères officiels discutés. Distinction claire données candidates / KB / alignement exploratoire / retrieval. |
| **B — Précision architecture et algorithmes proposés** | 3 | **2.7** | Architecture détaillée (encodeurs, dimensions, fusion, classifieur, pertes, manquantes, déséquilibre), équations, pseudo-code, baselines, protocole éval, intégration pipeline. Mineur : pas de prototype code (bonus). |
| **Rapport et démonstration** | 2 | **1.0** | PDF 15 pages conforme, structure respectée, refs présentes, cohérent avec code. **Pénalité 1.0** : démonstration 5-10 min **absente** (pas d'enregistrement, pas de script demo, pas de trace exécution scénario officiel). |
| **TOTAL** | **20** | **~17.1** | **Note finale prudente : 17/20** |

---

## 8. INCOHÉRENCES DÉTECTÉES — **MIS À JOUR APRÈS VÉRIFICATION GITHUB**

| Incohérence | Détail | Gravité | État vérifié |
|-------------|--------|---------|--------------|
| ~~**Remote GitHub absent**~~ | ~~`README.md` et `GIT_DVC_PUBLICATION_REPORT.md` documentent la récupération via `git clone <GITHUB_REPOSITORY_URL>` + `dvc pull`, mais **aucun repo GitHub n'existe**. Tag `task3` local seulement.~~ | ~~CRITICAL~~ | **RÉSOLU** — Repo public https://github.com/hxmz1/DL_Project |
| **Remote DVC distant absent** | `params.yaml:dvc.local_remote: "dvc-storage"` (local). `README.md` montre commande `dvc remote add -d gdrive gdrive://...` mais **jamais exécutée**. `GIT_DVC_PUBLICATION_REPORT.md` confirme : "Google Drive remote: not configured", "dvc push to Google Drive: not attempted". README GitHub : "No shared DVC remote is configured." | **CRITICAL** | **CONFIRMÉ** |
| ~~**CI GitHub non exécutée**~~ | ~~Workflow `.github/workflows/ci.yml` présent, mais **aucune exécution sur GitHub** (pas de repo). Exigence "CI fonctionnelle" non remplie.~~ | ~~HIGH~~ | **RÉSOLU** — 2 runs passants (23 nov 2026) |
| **Démonstration absente** | Livrable obligatoire "démonstration 5-10 min" — aucune trace (pas de vidéo, pas de script demo, pas de log horodaté). | **HIGH** | **CONFIRMÉ** |
| **Rapport `GIT_DVC_PUBLICATION_REPORT.md` vs réalité** | Ce rapport indique "Final corrected commit: pending", "Tag move: not performed" — confirme que la publication n'est pas finalisée. | **INFO** | Toujours valide |
| **Tag `task3` non poussé** | Tag existe en local seulement (`git tag` → `task3`). Page Tags GitHub : "There aren't any releases here". | **HIGH** | **CONFIRMÉ** |
| **Chiffres cohérents** | 2 484 CV, 24 catégories, 69 875 O*NET, splits 1737/371/376 — identiques dans code, rapports, data_card. | **OK** | — |
| **Nombre tests** | 21 tests pytest (fichier `test_data_quality.py` : 21 fonctions `test_*`) — cohérent avec rapports. | **OK** | — |
| **Pages PDF** | 15 pages — dans fourchette 10-15. | **OK** | — |

---

## 9. LISTE DES CORRECTIONS PRIORITAIRES

### CRITICAL (bloquants pour soumission conforme)

| # | Problème | Fichier concerné | Action recommandée | Résultat attendu | Critère officiel |
|---|----------|------------------|-------------------|------------------|------------------|
| 1 | **Aucun remote GitHub** — dépôt non publié | — | Créer repo GitHub privé, `git push -u origin main`, `git push origin task3` | Dépôt distant accessible, tag `task3` sur remote | A1.4, L1 |
| 2 | **Aucun remote DVC distant** — récupération impossible autre machine | `params.yaml`, `dvc config` | Configurer remote DVC (Google Drive recommandé) : `dvc remote add -d gdrive gdrive://FOLDER_ID`, `dvc remote modify gdrive gdrive_acknowledge_abuse true`, `dvc push` | Données versionnées récupérables sur toute machine | A1.4, A2.3 |
| 3 | **CI GitHub Actions non exécutée** | `.github/workflows/ci.yml` | Après push GitHub, vérifier exécution workflow sur Actions tab, corriger si échecs | Badge CI vert, proof-of-run | A2.6 |

### HIGH (impact note significatif)

| # | Problème | Fichier concerné | Action recommandée | Résultat attendu | Critère officiel |
|---|----------|------------------|-------------------|------------------|------------------|
| 4 | **Démonstration 5-10 min absente** | — | Enregistrer démo : (1) `make pipeline` complet, (2) `pytest tests/test_data_quality.py::test_fixture_kaggle_corrupted_fails -v` (échec contrôlé), (3) présenter `fusion_architecture_proposal.md` (schéma + équations) | Vidéo/script démo conforme livrable | L3 |
| 5 | **Tag `task3` non poussé** | — | `git push origin task3` après création remote | Tag sur remote | L1 |

### MEDIUM (améliorations qualité)

| # | Problème | Fichier concerné | Action recommandée | Résultat attendu | Critère officiel |
|---|----------|------------------|-------------------|------------------|------------------|
| 6 | **Prototype fusion (bonus) non réalisé** | `src/fusion/` | Implémenter prototype PyTorch minimal (DistilBERT + projection + fusion gate + classifieur) avec test unitaire dimensions sur batch fixture | Bonus valorisé, architecture validée par code | B4.1 (bonus) |
| 7 | **Détection dérive données absente** | `src/validation/` | Ajouter stage DVC `data_drift` comparant stats courantes vs référence (ex: `evidently` ou custom) | Bonus "Détection dérive" valorisé | A2.4 (bonus) |
| 8 | **Rapport qualité HTML automatique** | `reports/` | Générer `data_quality_report.html` via `pandas-profiling` ou `great_expectations` render | Bonus valorisé | A2.4 (bonus) |

### LOW (polish)

| # | Problème | Fichier concerné | Action recommandée | Résultat attendu |
|---|----------|------------------|-------------------|------------------|
| 9 | **Dockerfile absent** (bonus conteneurisation) | — | Ajouter `Dockerfile` multi-stage (base Python 3.11, deps, code, entrypoint pipeline) | Bonus conteneurisation |
| 10 | **Exécution planifiée collecte** (bonus) | — | Ajouter cron GitHub Actions ou système pour ré-exécuter ingestion périodiquement | Bonus collecte planifiée |

---

## 10. VERDICT FINAL — **MIS À JOUR APRÈS VÉRIFICATION GITHUB**

### CONCLUSION : **PARTIALLY READY** (proche de READY WITH MINOR CORRECTIONS)

**Justification précise** :
- Le **cœur technique (Parties A+B)** est **solide, complet et honnête** : pipeline DataOps fonctionnel, modulaire, reproductible, testé ; étude fusion rigoureuse, choix pertinent, architecture implémentable.
- **GitHub repo public ✅** (https://github.com/hxmz1/DL_Project), **CI GitHub Actions exécutée et passante ✅** (2 runs, 23 nov 2026).
- **Manquants restants** : **Tag `task3` non poussé sur GitHub**, **Remote DVC distant non configuré**, **Démonstration 5-10 min absente**.
- **Note réaliste : 17/20** — Le projet mérite une très bonne note sur le fond technique (17/20), ne perdant des points que sur le tag manquant, le remote DVC distant et la démonstration.

**Pour atteindre READY FOR SUBMISSION** : Il faut réaliser les **2 actions CRITICAL/HIGH restantes** :
1. Configurer remote DVC distant (Google Drive/S3) + `dvc push`
2. Pousser tag `task3` sur GitHub (`git push origin task3`)
3. Enregistrer démonstration 5-10 min
Les actions MEDIUM/LOW sont des bonus pour excellence.

---

## 11. PLAN D'ACTION FINAL (ORDRE OPTIMAL) — **MIS À JOUR APRÈS VÉRIFICATION GITHUB**

| Ordre | Action | Durée estimée | Dépendances | État |
|-------|--------|---------------|-------------|------|
| **1** | ~~Créer repo GitHub + push~~ | ~~15 min~~ | ~~GitHub CLI~~ | **✅ FAIT** — Repo public https://github.com/hxmz1/DL_Project |
| **2** | ~~Vérifier CI GitHub Actions~~ | ~~10-30 min~~ | ~~Repo GitHub~~ | **✅ FAIT** — 2 runs passants (23 nov 2026) |
| **3** | Configurer remote DVC Google Drive/S3 + `dvc push` | 20 min | Compte Google/S3, dossier/bucket créé, OAuth approuvé | **À FAIRE** |
| **4** | Pousser tag `task3` sur GitHub (`git push origin task3`) | 2 min | Repo GitHub existant | **À FAIRE** |
| **5** | Enregistrer démonstration 5-10 min (pipeline run, test échec, fusion archi) | 20 min | Pipeline + tests + rapports prêts | **À FAIRE** |
| **6** | Valider `git clone` + `dvc pull` + `dvc repro` + `pytest` sur machine vierge | 30 min | Étapes 3-4 terminées | **À FAIRE** |
| **7** (bonus) | Implémenter prototype PyTorch fusion + test unitaire | 2-4 h | Connaissance PyTorch, `src/fusion/` | Optionnel |
| **8** (bonus) | Ajouter Dockerfile, détection dérive, rapport HTML | 1-2 h | Optionnel | Optionnel |

**Temps total critique restant (étapes 3-6) : ~1h15** — faisable en une session.

---

**Fin du rapport d'audit indépendant.**  
*Ce rapport est basé exclusivement sur l'inspection en lecture seule du code, configurations, données, tests, rapports et preuves d'exécution locale. Aucune modification n'a été apportée au projet.*