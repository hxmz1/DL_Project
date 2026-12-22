# Audit technique et académique complet — Candidate Screening AI (Tâches 1 à 4)

> **Note (22/12/2026).** Cet audit décrit l'état du projet **avant** les corrections. Pour l'état actuel, voir `README.md`, `reports/TASK4_REPORT.md` et `reports/baseline_comparison.md`.

**Date de l'audit :** 22/12/2026
**Version auditée :** `main` @ `b36b4e4` (identique à `origin/main`), plus une modification locale non commitée de `src/features.py`
**Mode :** audit en lecture seule. Aucun fichier d'implémentation, jeu de données, commit, tag ou réglage DVC n'a été modifié. Seul ce rapport a été ajouté au projet. (La commande `dvc status` a toutefois nettoyé d'elle-même des verrous temporaires laissés par un `dvc repro` interrompu.)

**Légende des preuves :** VÉRIFIÉ · PARTIELLEMENT VÉRIFIÉ · DOCUMENTÉ SEULEMENT · NON IMPLÉMENTÉ · BLOQUÉ

---

## 1. Résumé exécutif

### Verdict : **NOT READY** (non prêt pour la soumission)

La Tâche 3 repose sur une base DataOps réelle et globalement saine. La Tâche 4 n'est pas soumissible en l'état.

### Réalisations principales
- Données réelles intègres : les empreintes SHA-256 des 5 fichiers bruts sont identiques à celles de la source `data-dl`.
- Découpage 1737 / 371 / 376 sans recouvrement d'identifiant ni de texte (y compris après normalisation et sur les 1000 premiers caractères).
- Pipeline DVC à étapes pour la préparation des données ; 28 tests passent **en local**.
- Code modulaire (encodeur, 4 modules de fusion, tête), suivi MLflow local réellement exécuté.

### Faiblesses critiques

| # | Constat | Conséquence |
|---|---|---|
| 1 | La règle `models/` de `.gitignore` exclut **tout `src/models/`**. Ce code n'a jamais été commité. | Sur GitHub, et sous le tag `task4`, le modèle n'existe pas. Un clone échoue avec `ModuleNotFoundError: No module named 'src.models'` (reproduit). |
| 2 | La CI GitHub Actions **échoue** sur les deux derniers commits (runs n°3 et n°4). | Exigence CI non satisfaite, visible publiquement. |
| 3 | **Bug d'arrêt anticipé** : la métrique cherchée est `val_macro_f1`, la clé réelle est `macro_f1`. | Le « meilleur » modèle est toujours celui de l'époque 1. Le 10,1 % publié est mesuré avec ces poids. |
| 4 | **Aucune seconde modalité.** `modalities: ["text"]`. | Il n'y a aucun apprentissage multimodal. La « gated fusion » entraînée n'a aucune porte (`gate_net = None`). |
| 5 | **Aucune baseline exécutée.** Aucun run, aucun `baseline_comparison.json`. | Les chiffres TF-IDF et Concat du rapport T4 n'ont aucune trace d'exécution. |
| 6 | Le rapport T4 contient des valeurs non mesurées, inexactes et une performance « projetée » de 80–85 %. | Risque sérieux pour l'intégrité académique de la soumission. |

**Échéance :** la consigne T4 fixe la remise au 07/12/2026. Cette date est dépassée de 15 jours. Ne déplacez aucun tag sans avoir vérifié la règle de l'encadrante.

---

## 2. Environnement et état du dépôt

### Structure
`configs/`, `data/{raw,interim,processed,features}`, `src/{ingestion,validation,preprocessing,alignment,fusion,data,models,pipeline}`, `tests/`, `scripts/`, `reports/`, `models/`, `mlruns/`, `dvc.yaml`, `dvc.lock`. Les paquets `src/training` et `src/evaluation` sont vides.

### Environnement
| Élément | Valeur vérifiée |
|---|---|
| Python | 3.11.9 (`.venv`) |
| PyTorch | 2.5.1 **CPU** (CUDA indisponible) |
| transformers / scikit-learn | 4.45.0 / 1.5.1 |
| MLflow / DVC | 2.16.2 / 3.67.1 |
| `pip check` | aucune dépendance cassée |
| Tests locaux | **28 passés** |
| `ruff check src tests` (commande de la CI) | **49 erreurs** |

### Git et GitHub
- Remote correct : `https://github.com/hxmz1/DL_Project.git`. `main` local = `origin/main`. Le dépôt est **public**.
- Tags présents en local et à distance : `task3` → `ecec1c6`, `task4` → `9331f22`. Le rapport T4 et la configuration finale sont postérieurs au tag `task4` ; la correction T3 `3f166ad` est postérieure au tag `task3`.
- **Absents de GitHub :** `src/models/` (8 fichiers), `params.yaml` (pourtant requis par `dvc.yaml` pour `params:`).
- **Présents à tort :** 2 484 PDF de CV dans Git (contraire à « jamais de données lourdes dans Git », et données personnelles sur un dépôt public) ; `reports/backups/synthetic_raw/*.csv` (données synthétiques hors de `tests/fixtures/`).
- Local non commité : `src/features.py` modifié, `data/features/` non suivi (cache partiel, train seulement).
- Recherche de motifs courants de jetons et secrets dans les fichiers suivis : aucune correspondance. `.dvc/config.local` est ignoré.

### DVC
- `dvc.lock` ne contient **que les étapes T3**. `features`, `train` et `evaluate` n'ont **jamais** été exécutées par DVC.
- `dvc status` : sorties `reports/metrics.json`, `reports/plots`, `reports/evaluation/metrics_test.json` manquantes.
- Remote par défaut : `../dvc-storage`, dossier local ignoré par Git. **Un tiers ne peut pas faire `dvc pull`.** Le cache n'est en outre pas entièrement synchronisé avec ce remote.
- Remote `gdrive` déclaré mais non par défaut : accès **BLOQUÉ** (non testé, authentification requise).

### MLflow
14 runs locaux, **tous du même modèle** (`model_type: fusion_retained`).

| Run | Époques | Batch | Test accuracy | Test macro-F1 | État |
|---|---|---|---|---|---|
| `b37c3dd7` | 6 | 16 | 0,1011 | 0,0477 | terminé, source des chiffres publiés |
| `0be5dc27` | 3 | 4 | 0,0559 | 0,0124 | terminé, non mentionné |
| `49df2f2d` | 3 (interrompu) | 16 | — | — | resté « RUNNING » |
| 11 autres | 0 métrique | — | — | — | échecs ou arrêts précoces |

`mlruns/` est ignoré par Git : l'évaluateur ne peut pas consulter les expériences depuis le dépôt.

---

## 3. Analyse des exigences officielles

Documents lus dans `C:\Users\Asus\Desktop\deeplearning_pproject_docs` (le nom réel diffère de celui indiqué dans la demande) : liste des 10 projets, consigne T3 (6 p.), consigne T4 (6 p.), et un rapport T4 en français (11 p.).

**Limite :** aucune consigne détaillée ni aucun barème pour les **Tâches 1 et 2** n'a été trouvé. Leur évaluation s'appuie sur la feuille de route (consigne T4, p. 1) et la fiche du projet 6. Aucune note n'est attribuée.

**Projet 6 — Assistant de présélection de candidatures.** Modalités : **texte (CV) + données numériques structurées** (années d'expérience, diplômes, résultats de tests). Sources : Kaggle Resume Dataset, O*NET, CV synthétiques anonymisés (autorisés par la fiche comme collecte propre). Vigilance : biais de recrutement et explicabilité.

| Tâche | Attendu | Livrables | Barème |
|---|---|---|---|
| T1 | Sources identifiées et justifiées pour chaque modalité | non précisés | indisponible |
| T2 | Scripts de collecte et de prétraitement par modalité | non précisés | indisponible |
| T3 | Pipeline automatisé, testé, versionné ; CI ; étude et choix de fusion ; architecture | tag `task3`, PDF 10–15 p., démo 5–10 min | /20 : 2 + 2 + 2,5 + 2,5 + 3 + 3 + 3 + 2 |
| T4 | Dataset/collate/augmentations ; baselines ; fusion ; MLOps ; analyse (≥ 3 graines) | tag `task4`, PDF 8–12 p., démo 5–10 min | /20 : 2,5 + 3 + 4,5 + 4 + 4 + 2 |

---

## 4. Audit détaillé par tâche

### Tâche 1 — Sources et stratégie de collecte — **PARTIAL**
- **Implémenté :** Kaggle (2 484 CV, 24 catégories) et O*NET (1 016 métiers ; 31 821, 18 200 et 18 838 lignes), conformes à la fiche. Fiche de données `reports/data_card.md`.
- **Preuves :** empreintes identiques à `data-dl` ; rapports d'ingestion.
- **Manques :** aucune source **candidat par candidat** pour la modalité numérique exigée ; pas de document T1 autonome dans le dépôt ; licences explicitement non renseignées dans la fiche de données ; URL des sources absentes de la fiche.
- **Problème de fond :** O*NET décrit des métiers, pas des candidats. Il ne constitue pas la « donnée structurée » du projet 6.

### Tâche 2 — Collecte et préparation — **PARTIAL**
- **Implémenté :** `src/ingestion/*`, `src/preprocessing/*`, `src/validation/*`. Intégrité VÉRIFIÉE. Aucune donnée synthétique dans `data/raw`.
- **Manques :** acquisition manuelle depuis un dossier local (pas de script de téléchargement) ; aucune extraction de variables structurées à partir des CV ; une seule modalité candidat préparée.
- **Incohérence :** les splits et l'entraînement lisent `data/interim/kaggle/resumes.csv`, pas `data/processed/text/kaggle_text_preprocessed.csv`. **La sortie du prétraitement n'est jamais consommée par le modèle.**
- **Qualité :** 1 CV vide (présent dans le test) ; 2 textes dupliqués, gérés par le découpage.

### Tâche 3 — DataOps et étude de fusion — **PARTIAL** (la plus avancée)

| Exigence | Statut | Observation |
|---|---|---|
| Arborescence et modularité | PASS | Conforme à l'exemple de la consigne. |
| Configuration externalisée | PARTIAL | `alignment/occupation_alignment.py` code en dur chemins et seuil ; deux fichiers de paramètres divergents. |
| Versionnement DVC | PARTIAL | Données brutes suivies ; remote non partageable ; PDF dans Git. |
| Commande unique | PARTIAL | `dvc repro` couvre le découpage, mais tente aussi l'entraînement T4 qui échouerait. `make pipeline` **ne produit pas les splits** (`run_pipeline.py` ne les appelle pas). |
| Tests de schéma et de fuite | PASS | Fixtures valides et corrompues, anti-fuite. |
| Cohérence inter-modalités | FAIL | Aucune modalité appariée à tester. |
| Contrôle critique bloquant | PASS | `run_pipeline.py` s'arrête si la validation échoue (lu dans le code). |
| CI | FAIL (actuellement) | Verte le 23/11/2026 (runs n°1 et 2), rouge depuis le 14/12. |
| Observabilité et data card | PARTIAL | Logs et rapports par étape ; distributions et licences incomplètes. |
| Étude bibliographique | PARTIAL | Les trois niveaux et les mécanismes sont cités ; synthèse très brève, peu analytique. Références « générales » ([1]) utilisées pour des mécanismes spécifiques (MCB/MFB). |
| Choix argumenté | PARTIAL | Honnête sur l'absence d'appariement, mais n'exploite aucune caractéristique mesurée (longueurs, classes, calcul). |
| Architecture et algorithmes | PARTIAL | Équations présentes ; concaténation 384 et porte 256 (porte entre vecteurs de 256 et 128 non définie telle quelle) ; pas de pseudo-algorithme d'entraînement. |
| Rapport 10–15 pages | PARTIAL | 15 pages, mais environ 8 400 caractères extraits (plusieurs pages quasi vides). Rendu visuel et schéma **non vérifiés** (poppler absent). |
| Démonstration | NOT VERIFIED | Lien Drive et MP4 local non visionnés. |

**Hypothèses non étayées :** aucune correspondance CV ↔ métier O*NET n'est vérifiée, et le projet le reconnaît correctement. L'alignement par `SequenceMatcher` est cependant inexploitable (ex. : `APPAREL → Tax Preparers`, `ARTS → Baristas`, `BANKING → Bakers`). Les « 24 mappages proposés, 0 non apparié » viennent d'un seuil de 0,30 trop permissif.

### Tâche 4 — Implémentation et entraînement — **FAIL**

#### A. Dataset et chargement
| Élément | Statut | Détail |
|---|---|---|
| Classe `Dataset`, masque, identifiant | PASS | `src/data/multimodal_dataset.py` |
| Collate et padding | PASS | `src/data/collate.py` |
| Réutilisation des splits T3 | PASS | aucun redécoupage |
| Augmentations à l'entraînement | **FAIL** | `get_training_augmentations` est importée mais **jamais appelée** (`train.py:353` sans `transforms`). |
| Modalités absentes | PARTIAL | branche `structured` factice ; `MultimodalModel` lève `ValueError` pour toute modalité autre que `text`. |
| Encodage des labels | PARTIAL | recalculé par split ; correct aujourd'hui, fragile. |
| Cache d'embeddings | PARTIAL | `features.py` écrit un cache que `train.py` **ne lit jamais**. |
| Troncature | Non traitée | médiane 984 tokens ; **90,6 % des CV d'entraînement dépassent 512**. |

#### B. Baselines
| Modèle | Statut |
|---|---|
| Unimodal texte | NON ÉTABLI : seul le modèle « fusion » à une modalité a été entraîné. |
| Unimodal numérique | NON IMPLÉMENTÉ |
| TF-IDF + régression logistique | CODE SEULEMENT (`scripts/run_baselines.py`), aucune exécution |
| Concaténation | CODE SEULEMENT, aucune exécution |
| Fusion tardive | Module présent, **non raccordable** à `MultimodalModel` |

`run_baselines.py` n'entraîne pas les modèles neuronaux : il recharge `best_model.pt` (poids « gated ») dans un modèle « concat », ce qui **échoue** (clés `fusion.projection.*` manquantes, reproduit). S'il réussissait, les deux lignes compareraient les mêmes poids.

#### C. Architecture de fusion
| Élément | Statut | Détail |
|---|---|---|
| Modularité `encoders/ fusion/ heads/` | PASS en local, **FAIL sur GitHub** | code non commité |
| Fusion à porte | **Inactive** | avec une modalité, `GatedFusion` est une simple couche linéaire. |
| Fidélité aux équations T3 | PARTIAL | porte scalaire et non vectorielle ; dimensions différentes ; écarts non justifiés. |
| Attention croisée | Code testé sur tenseurs aléatoires seulement | jamais entraînée |
| Dropout de modalité | **FAIL** | Avec une seule modalité, l'embedding texte est **mis à zéro dans environ 20 % des passes d'entraînement** (19 % mesuré sur 100 passes), pour le batch entier. |
| Pondération des classes | **FAIL** | `class_weights: true` ignoré : `nn.CrossEntropyLoss()` sans poids. Classes de train : 15 à 84 exemples. |
| Équilibre entre modalités, pertes auxiliaires | NON IMPLÉMENTÉ | — |

#### C.3 Tests unitaires
| Test exigé | Statut | Détail |
|---|---|---|
| Dimensions | PASS (local) | batch réel |
| Modalité manquante | **FAIL sur le fond** | le masque est `torch.ones` : **aucune modalité n'est absente**. |
| Sur-apprentissage d'un batch | PARTIAL | exige seulement perte < 50 % de l'initiale, pas « proche de zéro ». |
| Reproductibilité | PARTIAL | compare deux passes avant, pas deux entraînements. |
| Exécution en CI | **FAIL** | dépendent de `src/models` et de `data/processed/`, absents du dépôt. |

#### D. Entraînement et MLOps
| Élément | Statut | Détail |
|---|---|---|
| AdamW, taux différenciés, warmup cosinus, clipping | PASS | encodeur gelé : son taux est sans effet |
| Arrêt anticipé et meilleur checkpoint | **FAIL** | voir §5.1 |
| Graines | PARTIAL | pas de `torch.use_deterministic_algorithms` ni de générateur de DataLoader documenté |
| Temps par époque, mémoire | NON IMPLÉMENTÉ | — |
| `dvc repro` entraîne et évalue | **FAIL** | `train` déclare `reports/metrics.json` et `reports/plots`, que `train.py` **n'écrit jamais**. L'étape échouerait après l'entraînement. |
| MLflow : paramètres, courbes, artefacts | PARTIAL | présents en local |
| Hash Git | PASS | tag automatique MLflow |
| Version DVC / hash de `dvc.lock` | **FAIL** | non enregistré |
| Tag auteur, tags par type de modèle | FAIL | un seul type |
| Matrice de confusion en artefact | FAIL | absente |
| CI : entraînement de fumée | **FAIL** | `python -m src.train --config …` : le script lit `sys.argv[1]`, donc le chemin « `--config` ». `\| head -50` masquerait ensuite l'échec. |

#### E. Résultats et analyse — **FAIL**
Absents : comparaison unimodal / fusion simple / fusion retenue, 3 graines, masquage d'une modalité, matrice de confusion, courbes dans le rapport, temps mesurés.

---

## 5. Audit du code et de l'architecture

### 5.1 Bug principal : arrêt anticipé
`src/train.py:435` lit `early_stopping_metric = "val_macro_f1"`. `evaluate()` renvoie `macro_f1`. `src/train.py:467` obtient donc toujours `0` :
- époque 1 : `0 > -inf`, checkpoint sauvegardé ;
- époques 2 à 6 : `0 > 0` faux, patience épuisée, arrêt.

**Preuves :** `models/best_model.pt` contient `epoch = 0`, `macro_f1 = 0,0303` en validation. Le run compte exactement 6 époques (1 + patience 5). La macro-F1 de validation **montait encore** à l'époque 6 (0,2885).

### 5.2 Autres défauts

| Gravité | Défaut |
|---|---|
| CRITICAL | `.gitignore` : `models/` au lieu de `/models/` |
| HIGH | `params.yaml` (racine, ignoré) diverge de `configs/params.yaml`. DVC suit les clés du premier, le code lit par défaut le second ; les runs publiés utilisent le nom d'expérience `_v2` présent seulement dans le fichier racine. |
| HIGH | `ci.yml` : smoke training cassé et masqué |
| MEDIUM | `num_classes` = 24 par défaut via une clé `data.num_classes` inexistante |
| MEDIUM | `TextEncoder(pretrained=False)` charge tout de même le modèle préentraîné, juste pour obtenir le tokenizer |
| MEDIUM | Encodeur gelé laissé en mode `train()` : son dropout reste actif |
| LOW | `inspect_onet.py` à la racine, `ModalityDropout` dupliqué, paquets vides, 49 erreurs ruff |

---

## 6. Audit des expériences Deep Learning

### Résultat mesuré du projet (run `b37c3dd7`)
| Métrique de test | Valeur |
|---|---|
| Accuracy | 0,1011 |
| Macro-F1 | 0,0477 |
| Macro-précision / rappel | 0,0731 / 0,0929 |
| F1 pondéré | 0,0525 |
| Classes avec F1 > 0 | **6 / 24** |
| Paramètres | 66 794 392 au total, 431 512 entraînables |
| Durée | environ 54 min pour 6 époques, soit ~9 min/époque sur CPU |

Ce chiffre **n'est pas une évaluation valable** du modèle : il correspond aux poids de l'époque 1. Les 66,8 M paramètres pour un DistilBERT (~66,4 M) s'expliquent par l'encodeur gelé plus la tête.

### Référence calculée par l'auditeur (hors projet)
TF-IDF (5 000, 1–2 grammes) + régression logistique équilibrée, sur les **mêmes splits**, en mémoire, sans rien écrire dans le projet ; le CV vide est remplacé par une chaîne vide :

| Split | Accuracy | Macro-F1 |
|---|---|---|
| Validation | 0,669 | 0,627 |
| Test | 0,625 | 0,581 |

À ne pas reporter comme résultat du projet : reproduisez-le dans votre pipeline. Cela montre que la valeur « ≈ 45 % / 40 % » du rapport ne provient pas d'une mesure sur ces données, et que le modèle neuronal actuel est très loin d'une baseline classique.

### Validité scientifique
- **Fuite entre splits :** aucune détectée.
- **Raccourci :** 63 % des CV de test contiennent le nom de leur catégorie dans les 60 premiers caractères (titre du poste). La tâche est en partie triviale ; il faut le signaler et mesurer la performance avec titre masqué.
- **Sur/sous-apprentissage :** sous-apprentissage probable (perte d'entraînement 2,56 après 6 époques ; validation encore en progrès).
- **Protocole de test :** le test a été évalué à plusieurs reprises avec des configurations différentes (deux runs terminés). Fixez le protocole avant les prochaines mesures.
- **Éthique :** aucune analyse de biais, malgré le point de vigilance explicite du projet 6.

---

## 7. Analyse des rapports

### `reports/TASK4_REPORT.pdf` (13 pages, anglais)

| Affirmation | Classement | Réalité |
|---|---|---|
| Fusion multimodale CV + O*NET implémentée et entraînée | **NON IMPLÉMENTÉ** | texte seul |
| Modules concat, late, gated, cross-attention | PARTIELLEMENT VÉRIFIÉ | en local seulement |
| TF-IDF ≈ 45 % / 40 % | **NON VÉRIFIÉ, contredit** | aucune exécution ; mesure de contrôle 62,5 % / 58,1 % |
| Concat 10,1 % / 4,8 % | **DOCUMENTÉ SEULEMENT** | aucun run concat n'existe |
| DistilBERT gelé ≈ 10 % / 5 % | DOCUMENTÉ SEULEMENT | pas de run distinct |
| Gated 10,1 % / 4,8 % | VÉRIFIÉ (run), invalide (bug) | porte inactive |
| F1 classes 13, 19, 21 = 24,2 / 18,2 / 9,2 % | **FAUX** | MLflow : 25,3 / 13,8 / 0,0 % |
| « Meilleure validation (époque 5) : 28,9 % » en face d'un test à 10,1 % | TROMPEUR | 28,9 % est la dernière époque ; le test utilise l'époque 1 |
| « 3 Epochs » (titre) et « 6 epochs » (texte) | INCOHÉRENT | 6 |
| Pipeline DVC avec `train`/`evaluate` | DOCUMENTÉ SEULEMENT | jamais exécuté |
| « Comprehensive test suite » | PARTIELLEMENT VÉRIFIÉ | échoue sur un clone |
| 80–85 % projetés, « suitable for production » | **NON ÉTAYÉ** | à supprimer |
| ~5 min/époque | NON VÉRIFIÉ | ~9 min observées |

Forme : 13 pages pour 8–12 demandées ; auteurs « Student Team » ; balises `<b>` visibles dans un tableau ; caractères non rendus (`■`).

### `Rapport_Tache_4_DL_Project_FR (1).pdf` (11 pages, dossier de documentation)
Plus prudent : il signale l'absence de modalité appariée et demande confirmation des métriques. Il reprend toutefois les mêmes valeurs TF-IDF et Concat, à retirer. Il n'est pas versionné dans le dépôt.

### Rapports de Tâche 3
- `TASK3_REPORT.md` et `TASK3_IMPLEMENTATION_REPORT.md` : « 21 tests », « GitHub non configuré » — périmés.
- `GIT_DVC_PUBLICATION_REPORT.md` : indique « GitHub repository: not created » et « Ruff: passed » — faux aujourd'hui.
- `data_card.md` : « Do not claim a trained model » — à actualiser après T4.
- Trois documents de recommandation de fusion se contredisent (contexte par récupération, concaténation ou attention, porte).
- Une quinzaine d'audits T3 redondants encombrent `reports/`.

### Autres incohérences
- Le lien de démonstration T4 de `liens_tache4.txt` diffère de celui de `reports/TASK4_DEMO_video.md`. Vérifiez lequel remettre et ses droits d'accès.
- `reports/task4_demo_commands.md` est vide.

---

## 8. Tableau global de conformité

| Task | Requirement | Implementation Status | Evidence | Missing Work | Priority |
|---|---|---|---|---|---|
| T1 | Sources justifiées par modalité | PARTIAL | data card, ingestion | Source structurée par candidat, licences, document T1 | MEDIUM |
| T2 | Collecte et préparation par modalité | PARTIAL | `src/ingestion`, hashes | Variables structurées des CV, consommer `processed` | HIGH |
| T3 | Structure et configuration | PARTIAL | arborescence | Un seul fichier de paramètres | HIGH |
| T3 | Versionnement et reproductibilité | PARTIAL | `.dvc`, `dvc.lock` | Remote partageable, PDF hors Git | HIGH |
| T3 | Tests de qualité | PARTIAL | `test_data_quality.py` | Cohérence inter-modalités | HIGH |
| T3 | Orchestration et CI | FAIL | runs Actions n°3 et 4 | Réparer la CI | CRITICAL |
| T3 | Étude de fusion et choix | PARTIAL | 3 documents | Fusionner, argumenter avec mesures | MEDIUM |
| T3 | Architecture proposée | PARTIAL | `fusion_architecture_proposal.md` | Dimensions cohérentes, pseudo-code d'entraînement | MEDIUM |
| T3 | Rapport et démo | NOT VERIFIED | PDF 15 p. | Contenu réel 10–15 p., vérifier la démo | MEDIUM |
| T4 | Dataset, collate, augmentations, manquants | PARTIAL | `src/data` | Brancher les augmentations, vraie 2ᵉ modalité | HIGH |
| T4 | Baselines unimodales et fusion simple | FAIL | aucun run | Entraîner et évaluer chaque baseline | CRITICAL |
| T4 | Modèle de fusion | FAIL | `src/models` non commité | Commit, 2 modalités, dropout corrigé | CRITICAL |
| T4 | Tests du modèle | PARTIAL | 28 tests locaux | Test de modalité réellement absente | HIGH |
| T4 | Reproductibilité, DVC, MLflow | FAIL | `dvc.lock` sans `train` | Sorties DVC, hash de données, config unique | CRITICAL |
| T4 | CI avec smoke training | FAIL | Actions, `ci.yml` | Arguments CLI, fixtures, `pipefail` | CRITICAL |
| T4 | Résultats et analyse | FAIL | MLflow | Tableau, 3 graines, analyse | CRITICAL |
| T4 | Rapport 8–12 p. | FAIL | PDF 13 p. | Réécrire sur des mesures | CRITICAL |
| T4 | Démonstration | NOT VERIFIED | MP4, lien Drive | Refaire après corrections | MEDIUM |
| T4 | Tag `task4` sur la version finale | FAIL | tag sur `9331f22` | Nouveau tag après accord | HIGH |

---

## 9. Estimation académique

Ces notes sont des **estimations d'auditeur**, pas des notes officielles. T1 et T2 : aucune note, faute de barème.

### Tâche 3 — estimation : **11 à 13 / 20**
| Critère | Max | Estimation |
|---|---|---|
| Structure, modularité, configuration | 2 | 1,5 |
| Versionnement, reproductibilité | 2 | 1 |
| Tests de qualité | 2,5 | 1,75 |
| Orchestration et CI | 2,5 | 1,5 |
| Bibliographie et tableau | 3 | 2 |
| Justification du choix | 3 | 2 |
| Architecture et algorithmes | 3 | 2 |
| Rapport et démo | 2 | 1 (démo non vérifiée) |

Hypothèse : évaluation sur la version du tag `task3` ou proche. La CI était verte le 23/11.

### Tâche 4 — estimation : **4 à 6 / 20** (code local), **plus bas si seul GitHub est évalué**
| Critère | Max | Estimation |
|---|---|---|
| A — Dataset, collate, augmentations | 2,5 | 1 |
| B — Baselines et fusion simple | 3 | 0,5 |
| C — Fusion, modularité, tests | 4,5 | 1,5 |
| D — Reproductibilité, pipeline, suivi, CI | 4 | 1 |
| E — Résultats et analyse | 4 | 0,5 |
| Rapport et démo | 2 | 0,5 (démo non vérifiée) |

**Non vérifié :** contenu des vidéos, accès aux liens Drive, rendu visuel du PDF T3, remote Google Drive, journaux détaillés de GitHub Actions (seul le nom de l'étape en échec est connu ; la cause a été reproduite sur un clone).

---

## 10. Feuille de route des corrections

Ordre recommandé. **Aucune correction n'a été appliquée.** Les entraînements longs et toute réécriture d'historique demandent votre accord préalable.

### CRITICAL

**C1. Publier le code du modèle**
- *Pourquoi :* sans lui, rien n'est évaluable.
- *Fichiers :* `.gitignore`, `src/models/`.
- *Solution :* remplacer `models/` par `/models/`, puis commiter `src/models`.
- *Validation :* `git ls-files src/models`, puis clone neuf et `python -c "import src.models"`.
- *Attendu :* 8 fichiers listés, import réussi.

**C2. Réparer l'arrêt anticipé**
- *Pourquoi :* tous les résultats sont faux sans cela.
- *Fichiers :* `src/train.py`, nouveau test.
- *Solution :* retirer le préfixe `val_` à la lecture, et lever une erreur si la métrique est absente (pas de `0` par défaut).
- *Validation :* test unitaire avec métriques factices croissantes.
- *Attendu :* le checkpoint suit la meilleure époque.

**C3. Neutraliser le dropout de modalité unimodal**
- *Fichiers :* `src/models/multimodal.py`.
- *Solution :* n'appliquer le dropout qu'avec ≥ 2 modalités, par échantillon, en gardant toujours au moins une modalité.
- *Validation :* test sur 100 passes.
- *Attendu :* jamais toutes les modalités à zéro.

**C4. Créer une vraie seconde modalité**
- *Pourquoi :* exigence centrale du projet 6 et des tâches 3 et 4.
- *Fichiers :* nouvelle étape de pipeline, `src/models/encoders/tabular_encoder.py`, `multimodal_dataset.py`.
- *Solution recommandée :* extraire de chaque CV, **sans jamais utiliser la catégorie**, des variables numériques (années d'expérience, niveau de diplôme, nombre de compétences, sections présentes). En complément, des similarités entre le CV et les profils O*NET calculées à partir du texte seul. Indiquer clairement que ces variables sont *dérivées du même texte*, ce qui limite le gain attendu. Des CV synthétiques appariés sont autorisés par la fiche, mais à isoler et à valider avec l'encadrante.
- *Validation :* test de couverture et test que l'extraction ne dépend pas de `Category`.
- *Attendu :* vecteur structuré et masque par candidat.

**C5. Exécuter des baselines équitables**
- *Fichiers :* `scripts/run_baselines.py`, `multimodal.py` (fusion tardive).
- *Solution :* entraîner séparément TF-IDF+LR, texte seul, structuré seul, concaténation ou tardive, fusion retenue ; mêmes splits et protocole ; au moins 3 graines.
- *Validation :* `python scripts/run_baselines.py`.
- *Attendu :* un run MLflow par modèle et par graine, tableau moyenne ± écart-type.

**C6. Rendre `dvc repro` exécutable**
- *Fichiers :* `dvc.yaml`, `src/train.py`, `src/evaluate.py`, `params.yaml`.
- *Solution :* un seul fichier de paramètres ; produire réellement `metrics.json`, courbes et matrice de confusion ; enregistrer le hash de `dvc.lock` et l'auteur dans MLflow.
- *Validation :* `dvc repro` puis `dvc status`.
- *Attendu :* « Data and pipelines are up to date ».

**C7. Réparer la CI**
- *Fichiers :* `.github/workflows/ci.yml`, `src/train.py`, `tests/`.
- *Solution :* `argparse` (`--config`, `--epochs`, `--device`) ; petites fixtures pour les tests du modèle et le smoke training ; supprimer `| head -50` ; corriger les erreurs ruff.
- *Validation :* `ruff check src tests` ; `pytest -q` sur un clone neuf ; run Actions.
- *Attendu :* run vert.

**C8. Assainir le rapport T4**
- *Pourquoi :* des valeurs sans preuve exposent à une sanction.
- *Fichiers :* `reports/generate_task4_report.py`, PDF.
- *Solution :* supprimer immédiatement les chiffres TF-IDF et Concat non mesurés, les F1 par classe erronés et la projection ; décrire le bug et ses effets ; réécrire après C2 à C6. 8–12 pages, noms des auteurs.
- *Validation :* chaque chiffre relié à un identifiant de run.
- *Attendu :* aucune valeur sans source.

### HIGH
| # | Problème et intérêt | Solution et fichiers | Validation → attendu |
|---|---|---|---|
| H1 | Encodeur gelé, performances faibles | Dégeler les 2 dernières couches (`params.yaml`, `train.py`) ; **GPU nécessaire** (la machine est CPU) | run comparatif → F1 au-dessus de la baseline ou résultat négatif analysé |
| H2 | 90,6 % des CV tronqués | Découpage en fenêtres ou tête + queue (`collate.py`) | ablation → effet mesuré |
| H3 | Augmentations et poids de classes ignorés | Brancher dans `train.py` | test dédié → poids et transformations actifs sur train uniquement |
| H4 | Test « modalité manquante » factice ; tests faibles | `tests/test_model.py` | `pytest tests/test_model.py` → masque à False, perte < 0,05, deux entraînements identiques |
| H5 | DVC non partageable | Remote Drive par défaut ou dossier partagé, documenté | clone neuf + `dvc pull` → données récupérées |
| H6 | PDF et données synthétiques dans Git | `git rm --cached`, DVC pour les PDF (réécriture d'historique **facultative et destructive**, à décider séparément) | `git ls-files data` → aucun PDF |
| H7 | `make pipeline` sans splits | `run_pipeline.py` | exécution → fichiers de splits produits |
| H8 | Tag `task4` obsolète | Nouveau tag (ex. `task4-v2`) après accord de l'encadrante | `git ls-remote --tags` |

### MEDIUM
- Unifier les trois documents de fusion et justifier par des mesures ; corriger les dimensions.
- Étoffer le rapport T3 (schéma du pipeline, contenu réel) et actualiser les affirmations périmées.
- Rédiger une note T1/T2 (sources, URL, licences, justification).
- Ajouter l'analyse du raccourci « titre de poste » et des biais.
- Refaire les deux démonstrations et vérifier les droits des liens.

### LOW
- Archiver les audits redondants, supprimer `inspect_onet.py` et le code dupliqué, remplir ou retirer `task4_demo_commands.md`.

---

## 11. Verdict final

# NOT READY

1. Le modèle de la Tâche 4 est **absent du dépôt GitHub** et du tag `task4`.
2. La **CI est rouge**.
3. Le seul résultat mesuré est **invalidé par un bug** de sélection du checkpoint.
4. **Aucune multimodalité** ni **aucune baseline** n'a été exécutée.
5. Le rapport contient des **valeurs non étayées ou fausses**.

**Situation par tâche :** aucune n'est entièrement terminée. T1, T2 et T3 sont partielles ; T4 est en échec.

**Effort minimal pour redevenir défendable :** C1, C2, C3, C8 (corrections courtes), puis C7 et C6, puis C4 et C5 (le travail de fond).
