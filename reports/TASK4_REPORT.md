# Tâche 4 - Implémentation et évaluation du modèle multimodal

Projet 6 : assistant de présélection de candidatures. Auteur : Hamza Ataoui, [nom du binôme à compléter].

Version du 22/12/2026. Tous les chiffres proviennent d'une exécution de `dvc repro` sur CPU ; les fichiers sources sont `reports/baseline_comparison.json`, `reports/metrics.json` et `reports/training_history.json`.

## 1. Résumé

La fusion retenue en tâche 3 (porte vectorielle, GMU) obtient une macro-F1 de test de **0,435 ± 0,030** sur 3 graines. Elle **ne dépasse pas** le meilleur modèle unimodal neuronal (texte, 0,462 ± 0,022) ni la concaténation (0,452 ± 0,016). Une référence classique, TF-IDF avec régression logistique, atteint 0,581. L'hypothèse de la tâche 3 n'est donc pas confirmée dans les conditions testées : encodeur DistilBERT gelé et modalité structurée dérivée du même CV.

Le système répond à la tâche (classer un CV parmi 24 catégories) mais son niveau ne permet aucun usage de décision sur des candidats.

## 2. Chargement des données

### 2.1 Données et découpage

| Partie | CV | Usage |
|---|---|---|
| Entraînement | 1 737 | apprentissage, statistiques de normalisation, poids de classes |
| Validation | 371 | arrêt anticipé et choix de la meilleure époque |
| Test | 376 | mesure finale |

Découpage stratifié 70/15/15 (graine 42), groupé par texte normalisé identique : aucun CV ni doublon textuel n'apparaît dans deux parties. Le corpus compte 2 484 CV, dont 1 au texte vide et 46 de longueur aberrante (conservés).

### 2.2 Modalités

- **Texte** : au plus 3 fenêtres de 510 tokens, encodées par DistilBERT gelé, moyennées en un vecteur de 768 valeurs puis mises en cache (`src/features.py`).
- **Structurée** : 33 caractéristiques, soit 10 caractéristiques de profil et 23 similarités TF-IDF avec les grands groupes de métiers O*NET (`src/data/tabular_features.py`). La catégorie n'intervient jamais dans leur calcul. Standardisation apprise sur l'entraînement seulement.

### 2.3 Dataset et collate

`MultimodalDataset` renvoie pour chaque exemple : `inputs` (un tenseur par modalité), `mask` (présence), `y` et `id`. `collate_batch` empile par modalité, complète les tenseurs de tailles différentes et construit les masques booléens. Le chargement refuse un cache de représentations dont les identifiants ne correspondent pas au découpage.

### 2.4 Augmentation

Appliquée à l'entraînement seulement :

- texte : remplacement par synonymes, suppression, échange et insertion de mots. Une vue augmentée par CV est calculée une fois avec le cache ; à chaque époque le modèle tire la vue originale ou augmentée ;
- structurée : bruit gaussien d'écart type 0,05 sur les valeurs standardisées.

Validation et test utilisent toujours les données d'origine ; un test unitaire le vérifie.

### 2.5 Modalités manquantes

Chaque modalité a un masque de présence. Pendant l'entraînement, un dropout de modalité (p = 0,1) masque une modalité par exemple sans jamais masquer les deux. La porte est forcée vers la modalité présente.

## 3. Modèles comparés

Toutes les variantes partagent les mêmes découpages, encodeurs, tête, optimiseur et graines. Seuls les modalités et le module de fusion changent, par configuration (`experiments.variants`).

| Modèle | Modalités | Fusion |
|---|---|---|
| `tfidf-logreg` | texte | référence classique, hors réseau de neurones |
| `unimodal-texte` | texte | aucune |
| `unimodal-tabulaire` | structurée | aucune |
| `fusion-simple-concat` | les deux | concaténation puis projection |
| `fusion-simple-late` | les deux | une tête par modalité, moyenne des logits |
| `fusion-retenue` | les deux | porte vectorielle (GMU) |

Une variante par attention croisée est implémentée et testée, mais n'a pas été comparée.

## 4. Implémentation de la fusion

![Architecture implémentée](figures/architecture.png)

### 4.1 Fidélité à la spécification

Soit z_t la projection du texte et z_s la sortie du MLP structuré, toutes deux de dimension 256 :

g = σ(W_g [z_t ; z_s] + b_g)

z = g ⊙ z_t + (1 - g) ⊙ z_s

Si une modalité est absente, sa représentation est annulée et g vaut 1 ou 0. La tête est un MLP 256 → 128 → 24. La perte est l'entropie croisée pondérée par classe, plus 0,3 fois la moyenne des pertes de deux classifieurs auxiliaires, un par modalité.

### 4.2 Modularité

| Fichier | Contenu |
|---|---|
| `src/models/encoders/text_encoder.py` | fenêtrage, encodeur DistilBERT, projection |
| `src/models/encoders/tabular_encoder.py` | MLP structuré |
| `src/models/fusion/` | `concat`, `gated`, `late`, `cross_attention` |
| `src/models/multimodal.py` | assemblage à partir de la configuration, dropout de modalité |
| `src/training/runner.py` | boucle d'entraînement, évaluation, suivi |

Changer de fusion revient à changer `model.fusion.name` dans `configs/params.yaml`.

### 4.3 Écarts par rapport à la tâche 3

| Point | Prévu | Réalisé | Raison et effet |
|---|---|---|---|
| Encodeur texte | gelé, dégel progressif si GPU | gelé | pas de GPU ; `unfreeze_last_n` existe mais n'a pas été exécuté |
| Augmentation de texte | vues tirées à l'entraînement | 1 vue augmentée précalculée | recalculer les représentations à chaque époque est trop coûteux sur CPU ; diversité limitée |
| Attention croisée | alternative documentée | implémentée, non comparée | hors des références demandées |
| Précision mixte | activée | sans effet | ne s'applique qu'au GPU |
| Résultat attendu | la porte égale ou dépasse les références | non confirmé | voir section 7 |

### 4.4 Tests du modèle

`tests/test_model.py` vérifie : la forme de sortie à partir d'un lot du DataLoader pour les quatre fusions ; qu'une modalité absente n'a réellement aucun effet ; que la porte est un vecteur entre deux modalités ; que le dropout de modalité ne vide jamais un exemple ; que chaque fusion surapprend un lot unique (perte inférieure à 0,05) ; que deux entraînements avec la même graine sont identiques ; et que l'augmentation reste limitée à l'entraînement.

## 5. Protocole expérimental

| Élément | Valeur |
|---|---|
| Optimiseur | AdamW, taux 1e-3 (encodeurs, fusion, tête), décroissance 0,01 |
| Planificateur | montée linéaire sur 10 % puis cosinus |
| Lot, époques | 32, 40 au maximum |
| Arrêt anticipé | macro-F1 de validation, patience 6 |
| Écrêtage du gradient | norme 1 |
| Déséquilibre | poids de classes calculés sur l'entraînement |
| Graines | 42, 43, 44 |
| Matériel | CPU, 12 cœurs |

La meilleure époque est choisie sur la validation ; chaque modèle est ensuite évalué une fois sur le test. Les écarts types sont calculés sur les 3 graines. Sur 376 CV de test, un CV représente environ 0,27 point d'exactitude.

### 5.1 Pipeline, suivi et intégration continue

`dvc repro` enchaîne ingestion, validation, prétraitement, découpage, caractéristiques, représentations, entraînement, évaluation et comparaison. Chaque run MLflow d'un réseau (expérience `candidate_screening_task4_final`) porte les tags `model_type`, `author`, `git_commit`, l'empreinte des données et celle de `dvc.lock`, avec paramètres, métriques par époque, modèle, courbes, matrice de confusion et résultats par classe.

```text
dvc repro
mlflow ui --backend-store-uri ./mlruns
python -m pytest -q
python scripts/run_fixture_pipeline.py
```

Le workflow GitHub Actions exécute le lint, les tests et le pipeline réduit sur des CV synthétiques. Ces commandes passent en local ; le résultat sur GitHub n'est visible qu'après publication.

## 6. Résultats

### 6.1 Tableau comparatif (test, moyenne ± écart type)

| Modèle | Modalités | Macro-F1 | Exactitude | Macro-F1 val. | Paramètres entraînables | s/époque |
|---|---|---|---|---|---|---|
| tfidf-logreg | texte | 0,581 | 0,625 | 0,627 | - | - |
| unimodal-texte | texte | 0,462 ± 0,022 | 0,491 ± 0,030 | 0,491 ± 0,011 | 233 624 | 0,2 |
| unimodal-tabulaire | structurée | 0,406 ± 0,002 | 0,448 ± 0,005 | 0,441 ± 0,008 | 74 392 | 0,2 |
| fusion-simple-concat | les deux | 0,452 ± 0,016 | 0,486 ± 0,013 | 0,474 ± 0,010 | 415 944 | 0,4 |
| fusion-simple-late | les deux | 0,436 ± 0,022 | 0,475 ± 0,019 | 0,479 ± 0,007 | 308 016 | 0,3 |
| fusion-retenue | les deux | 0,435 ± 0,030 | 0,475 ± 0,027 | 0,462 ± 0,005 | 415 432 | 0,4 |

La référence TF-IDF est déterministe, d'où une seule exécution. La durée par époque ne comprend pas le calcul initial des représentations DistilBERT, fait une fois : environ 61 min pour l'entraînement (augmentation comprise) et 2 min pour chacune des parties validation et test. Les modèles utilisant le texte comptent en plus 66 362 880 paramètres gelés.

![Macro-F1 de test par modèle](plots/comparison/macro_f1_comparison.png)

### 6.2 Gain par rapport au meilleur unimodal

| Modèle | Écart de macro-F1 avec unimodal-texte | Coût en paramètres entraînables |
|---|---|---|
| fusion-simple-concat | -0,010 | +78 % |
| fusion-simple-late | -0,026 | +32 % |
| fusion-retenue | -0,027 | +78 % |

Aucune fusion n'apporte de gain. Les écarts entre les trois fusions sont plus petits que leurs écarts types : avec 3 graines, on ne peut pas les classer.

### 6.3 Modalité masquée au test

| Modèle | Complet | Sans texte | Sans structurée |
|---|---|---|---|
| fusion-simple-concat | 0,452 | 0,386 ± 0,005 | 0,445 ± 0,015 |
| fusion-simple-late | 0,436 | 0,391 ± 0,016 | 0,389 ± 0,009 |
| fusion-retenue | 0,435 | 0,396 ± 0,004 | 0,407 ± 0,049 |

La fusion retenue reste utilisable avec une seule modalité : elle perd 0,03 à 0,04 point de macro-F1. Elle reste toutefois en dessous des modèles entraînés sur cette seule modalité (0,462 pour le texte, 0,406 pour la structurée). La concaténation s'appuie surtout sur le texte.

La porte accorde en moyenne 0,37 au texte et 0,63 à la branche structurée. Cette valeur décrit le mélange, pas la contribution causale de chaque modalité.

### 6.4 Raccourci de l'intitulé du métier

En retirant des CV les mots de leur catégorie, la référence TF-IDF passe de 0,581 à 0,511 de macro-F1. Une part de la performance vient donc de l'intitulé écrit dans le CV. Cette sonde n'a été appliquée qu'à TF-IDF, et elle utilise la vraie étiquette pour masquer : elle mesure une dépendance, ce n'est pas un résultat de modèle.

## 7. Analyse

### 7.1 Courbes d'apprentissage

![Fusion retenue, graine 42](plots/comparison/fusion-retenue_learning_curves.png)

![Unimodal texte, graine 42](plots/comparison/unimodal-texte_learning_curves.png)

**Sous-apprentissage.** La macro-F1 d'entraînement plafonne vers 0,6 : les représentations gelées limitent ce que les couches supérieures peuvent apprendre. La mesure d'entraînement est prise avec dropout et augmentation, elle est donc pessimiste.

**Surapprentissage.** Modéré mais présent. Pour la fusion retenue (graine 42), la perte de validation est minimale vers l'époque 10 puis remonte, et l'écart entraînement-validation de macro-F1 atteint environ 0,13 à la dernière époque. L'arrêt anticipé conserve l'époque 9.

### 7.2 Pourquoi la fusion n'aide pas

Ces explications sont des hypothèses ; aucune n'a été isolée par une expérience dédiée.

1. **Modalité structurée redondante.** Elle est calculée à partir du même texte et n'apporte pas d'information indépendante.
2. **Peu de données pour une porte.** 415 000 paramètres pour 1 737 exemples ; la variance entre graines est la plus forte pour la porte.
3. **Représentation texte faible.** La moyenne des états de DistilBERT gelé dilue les mots distinctifs que TF-IDF conserve.

### 7.3 Erreurs par classe (fusion retenue, graine 42)

![Matrice de confusion au test](plots/comparison/fusion-retenue_confusion_matrix.png)

Les mieux reconnues : HR (F1 0,79), CONSTRUCTION (0,71), CHEF et TEACHER (0,67). Les moins reconnues : BPO (0,00, 4 CV au test), CONSULTANT (0,08), BANKING (0,09). Confusions fréquentes : ADVOCATE vers HEALTHCARE, ARTS vers TEACHER, FINANCE vers ACCOUNTANT, CONSULTANT vers INFORMATION-TECHNOLOGY. BUSINESS-DEVELOPMENT attire des CV de SALES et de BANKING. Ces catégories désignent des fonctions ou des secteurs qui se recouvrent.

### 7.4 Coût

La fusion retenue a 1,8 fois plus de paramètres entraînables que le modèle texte et environ le double de durée par époque, sans gain. Sur ces résultats, le choix raisonnable parmi les réseaux testés serait le modèle texte seul ; en performance pure, ce serait TF-IDF, bien moins coûteux.

## 8. Limites

- Les runs ont été produits avant le commit des modifications : leur tag `git_commit` désigne le commit précédent. Relancer après le commit rétablit la traçabilité.
- Trois graines et un seul découpage : la variance due aux données n'est pas mesurée.
- Encodeur gelé : aucun résultat sur l'affinage.
- Corpus anglais d'une seule source ; les catégories viennent de la recherche sur le site d'origine et peuvent être bruitées.
- Aucun attribut protégé annoté : l'équité n'est pas évaluée. Le texte n'est pas anonymisé.
- La fusion retenue avait été choisie avant les mesures ; elle est conservée pour la comparaison et non parce qu'elle est la meilleure.

## 9. Pistes pour la tâche 5

1. Affiner les dernières couches de DistilBERT sur GPU (`model.encoders.text.unfreeze_last_n`), puis refaire la comparaison.
2. Ajouter TF-IDF comme troisième représentation, ou le fusionner avec la sortie du modèle texte.
3. Construire une modalité structurée indépendante du texte (années d'expérience vérifiées, diplômes saisis).
4. Passer à 5 graines et à une validation croisée.
5. Anonymiser les CV et évaluer les biais avant tout usage.
6. Servir le modèle avec une interface qui affiche les 3 catégories les plus probables et laisse la décision à une personne.
