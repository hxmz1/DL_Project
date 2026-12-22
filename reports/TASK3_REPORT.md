# Tâche 3 - Pipeline DataOps et étude de la fusion multimodale

Projet 6 : assistant de présélection de candidatures. Auteur : Hamza Ataoui, [nom du binôme à compléter].

Version révisée du 22/12/2026. Elle remplace la version initiale, dont les recommandations de fusion se contredisaient et dont la modalité structurée n'existait pas encore.

## 1. Introduction

### 1.1 Problème

Un recruteur reçoit des CV de format libre et doit les orienter vers une famille de métiers. Le système proposé classe un CV parmi 24 catégories à partir de deux représentations : son texte et un ensemble de caractéristiques numériques. Il s'agit d'une aide à l'orientation, pas d'un outil de décision : aucune candidature n'est acceptée ou rejetée par le modèle.

### 1.2 Données

| Source | Contenu | Volume | Licence |
|---|---|---|---|
| Kaggle Resume Dataset (livecareer.com) | CV en texte et HTML, catégorie | 2 484 CV, 24 classes | CC0 (déclarée par le déposant) |
| O*NET (USDOL/ETA) | métiers, descriptions, tâches, compétences | 1 016 métiers, 69 875 lignes sur 4 fichiers | CC BY 4.0 |

Les deux sources ne partagent aucun identifiant de candidat. O*NET est donc un référentiel de connaissances, jamais une vérité de terrain sur une personne.

### 1.3 Caractéristiques mesurées

Ces mesures guident les choix d'architecture des sections 4 et 5.

| Mesure | Valeur | Conséquence |
|---|---|---|
| CV étiquetés | 2 484 | peu de données : encodeur pré-entraîné gelé, fusion légère |
| Tokens DistilBERT, médiane / 90e percentile | 984 / 1 539 | une seule fenêtre de 512 tokens tronquerait 90,6 % des CV |
| Déséquilibre à l'entraînement | 15 à 84 CV par classe | pondération des classes, macro-F1 |
| Texte vide | 1 CV | masque de présence obligatoire |
| Appariement CV-métier O*NET | aucun vérifié | pas de perte contrastive supervisée |

### 1.4 Objectifs de la tâche

1. Reconstruire les données avec contrôles de qualité par une seule commande.
2. Versionner données, code et paramètres.
3. Étudier les méthodes de fusion et en choisir une, justifiée par les données.
4. Spécifier l'architecture et les algorithmes implémentés en tâche 4.

\newpage

## 2. Architecture DataOps

### 2.1 Vue d'ensemble

![Étapes du pipeline DVC](figures/pipeline.png)

Toutes les étapes sont déclarées dans `dvc.yaml`. `dvc repro` reconstruit l'ensemble à partir des fichiers bruts, puis entraîne et évalue le modèle. DVC ne rejoue que les étapes dont le code, les données ou les paramètres ont changé.

### 2.2 Organisation du code

| Dossier | Rôle |
|---|---|
| `src/ingestion` | lecture et contrôle des fichiers Kaggle et O*NET |
| `src/validation` | schéma, manquants, doublons, plages, aberrants |
| `src/preprocessing` | nettoyage du texte, découpage par candidat |
| `src/data` | caractéristiques numériques, dataset, collate, augmentations |
| `src/alignment` | rapprochement exploratoire catégories - métiers |
| `src/models` | encodeurs, fusions, tête de classification |
| `src/training` | boucle d'entraînement, métriques, suivi MLflow |
| `configs/params.yaml` | paramètres et chemins, source unique |

Aucun seuil ni chemin de données n'est recopié dans DVC : les étapes référencent les clés de `configs/params.yaml`.

### 2.3 Étapes

| Étape | Entrées | Sorties |
|---|---|---|
| `kaggle_ingestion` | CSV brut | CSV intermédiaire, rapport d'ingestion avec SHA-256 |
| `onet_ingestion`, `onet_validation`, `onet_preparation` | 4 CSV O*NET | rapports, copies intermédiaires |
| `validation` | données intermédiaires | rapport qualité ; arrêt si erreur critique |
| `preprocessing` | données intermédiaires | texte aux espaces normalisés, synthèses O*NET |
| `candidate_split` | texte prétraité | train, validation, test et statistiques |
| `tabular_features` | splits, O*NET | 33 caractéristiques par candidat |
| `alignment` | split d'entraînement, O*NET | rapport exploratoire |
| `features` | splits | représentations DistilBERT mises en cache |
| `train`, `evaluate`, `baselines` | features | modèle, métriques, figures, runs MLflow |

### 2.4 Découpage sans fuite

Le découpage est stratifié (70/15/15, graine 42) et appliqué à des groupes de CV dont le texte normalisé est identique. Un identifiant ou un texte ne peut donc pas apparaître dans deux parties. Les statistiques apprises (standardisation, poids de classes) viennent de l'entraînement seulement. Le vocabulaire TF-IDF des similarités métiers vient d'O*NET seulement.

### 2.5 Qualité des données

| Contrôle | Règle | Effet |
|---|---|---|
| Schéma et types | colonnes attendues, types | échec |
| Identifiants | manquants ou dupliqués | échec |
| Catégorie vide | interdite | échec |
| Valeurs manquantes | seuils d'alerte et critique configurés | alerte puis échec |
| Aberrants | longueur de CV au-delà de 3 écarts interquartiles | alerte, ligne conservée |
| Intégrité O*NET | codes SOC connus, plages numériques | échec |
| Cohérence entre modalités | un et un seul vecteur numérique par candidat, sans étiquette | échec |
| Fuite | intersections entre splits | échec |

Les tests correspondants sont dans `tests/`, avec des fixtures valides et volontairement corrompues sous `tests/fixtures/`.

### 2.6 Versionnement et reproductibilité

Les fichiers bruts sont suivis par DVC et jamais modifiés. `dvc.lock` enregistre l'empreinte de chaque dépendance et de chaque sortie. Le code et les paramètres sont suivis par Git. Un remote DVC local est configuré, ainsi qu'un remote Google Drive qui demande l'authentification du propriétaire.

Récupération documentée :

```text
git clone <dépôt>
python -m venv .venv puis pip install -r requirements.txt
dvc pull          # données brutes depuis le remote
dvc repro         # reconstruction, entraînement, évaluation
```

### 2.7 Intégration continue

Le workflow GitHub Actions exécute le lint (`ruff`), l'ensemble des tests, puis le pipeline réduit : contrôle qualité, découpage, caractéristiques, représentations et une époque d'entraînement CPU sur des CV synthétiques. Un second job vérifie la définition du pipeline DVC. Le résultat réel d'une exécution se lit dans l'onglet Actions du dépôt ; la présence du fichier de workflow ne le prouve pas.

### 2.8 Observabilité

Chaque étape écrit un journal dans `logs/` et un rapport JSON dans `reports/` : volumes, valeurs manquantes, doublons, empreintes. L'entraînement enregistre par époque la perte, la macro-F1, la durée et la mémoire, dans MLflow et dans `reports/training_history.json`.

### 2.9 Choix des outils

| Besoin | Outil retenu | Justification | Alternative écartée |
|---|---|---|---|
| Versionnement des données et pipeline | DVC 3.67 | étapes déclaratives, cache par empreinte, remotes simples, s'ajoute à Git | orchestrateur serveur (Airflow) : infrastructure inutile à cette échelle |
| Manipulation tabulaire | pandas | volumes de l'ordre de 10^5 lignes, en mémoire | Spark : surdimensionné |
| Contrôles de qualité | fonctions Python testées par pytest | règles peu nombreuses, lisibles, sans dépendance supplémentaire | Great Expectations : plus complet mais plus lourd à configurer |
| Lint | ruff | rapide, une seule dépendance | flake8 et isort séparés |
| Intégration continue | GitHub Actions | intégré au dépôt | serveur CI dédié |
| Apprentissage | PyTorch 2.5, Transformers 4.45 | écosystème des encodeurs pré-entraînés | TensorFlow |
| Suivi d'expériences | MLflow en stockage local | paramètres, courbes, artefacts et interface de comparaison sans compte externe | service hébergé : envoi de données à un tiers |
| Versions | `requirements.txt` épinglé | reproduction du même environnement | versions libres |

### 2.10 Scénarios de défaillance

| Situation | Comportement attendu |
|---|---|
| Fichier brut absent | l'étape d'ingestion échoue avec le chemin manquant ; `dvc pull` le restaure |
| Colonne manquante ou identifiant dupliqué | la validation échoue et les étapes suivantes ne s'exécutent pas |
| Cache de représentations issu d'un autre découpage | le chargement compare les identifiants et refuse de continuer |
| Candidat sans caractéristiques numériques | contrôle de cohérence en échec |
| Modification d'un paramètre | DVC rejoue uniquement les étapes qui le référencent |

\newpage

## 3. État de l'art de la fusion multimodale

Soit deux modalités de représentations h_t (texte) et h_s (structuré).

### 3.1 Niveaux de fusion

**Fusion précoce.** Les entrées ou caractéristiques brutes sont concaténées avant un modèle unique. Les interactions sont apprenables dès la première couche, mais les modalités doivent être compatibles en échelle et en dimension, et l'absence d'une modalité n'a pas de traitement naturel [1].

**Fusion tardive.** Un modèle par modalité produit des scores qui sont combinés (moyenne, vote, pondération apprise). Elle tolère bien une modalité absente et reste lisible, mais ne modélise aucune interaction entre représentations [1].

**Fusion intermédiaire.** Chaque modalité est encodée dans un espace latent, puis les représentations sont combinées et la tête de décision apprise de bout en bout. C'est la famille la plus riche en variantes [1].

### 3.2 Mécanismes

**Concaténation et somme pondérée.** z = MLP([h_t ; h_s]). Simple et efficace quand les données sont rares ; les interactions sont implicites.

**Portes (GMU).** Une porte apprise décide, dimension par dimension, de la part de chaque modalité [4]. Coût faible, comportement interprétable.

**Modulation (FiLM).** Une modalité produit des coefficients d'échelle et de biais appliqués aux caractéristiques de l'autre [5]. Adaptée quand une modalité conditionne clairement l'autre.

**Tensorielle (TFN) et faible rang (LMF).** TFN calcule le produit externe des représentations augmentées d'un 1, donc toutes les interactions [2]. LMF l'approxime par des facteurs de faible rang pour réduire le coût [3].

**Bilinéaire compacte (MCB, MFB).** MCB projette le produit externe par hachage et convolution dans le domaine de Fourier [12] ; MFB le factorise puis somme par blocs [13].

**Attention croisée et Transformers multimodaux.** Les tokens d'une modalité interrogent ceux de l'autre [6]. Puissant quand les deux modalités sont des séquences alignables, coûteux et gourmand en données.

**Goulots d'attention.** Les échanges entre modalités passent par quelques tokens partagés, ce qui limite le coût et force la sélection de l'information [7].

**Alignement contrastif (type CLIP).** Deux encodeurs sont entraînés à rapprocher les paires correspondantes [8]. Exige de nombreuses paires fiables.

**Graphes.** Les entités et relations (compétences, métiers) forment un graphe sur lequel on propage l'information [1]. La construction du graphe ajoute une source d'erreur.

### 3.3 Difficultés

- **Hétérogénéité** : un long texte et un vecteur de 33 nombres n'ont ni la même dimension ni la même densité d'information.
- **Alignement** : sans paires vérifiées, un alignement appris reflète surtout le vocabulaire.
- **Modalités manquantes** : elles doivent être signalées, pas remplacées par des zéros interprétés comme des valeurs.
- **Déséquilibre entre modalités** : la modalité la plus informative peut monopoliser le gradient ; des pertes unimodales auxiliaires atténuent ce phénomène [14].
- **Coût** : le matériel disponible est un CPU.
- **Interprétabilité et biais** : en recrutement, un score doit pouvoir être expliqué et contrôlé [16].

## 4. Tableau comparatif et choix

| Approche | Principe | Avantages | Limites | Conditions d'usage | Réf. |
|---|---|---|---|---|---|
| Précoce | concaténer les entrées | simple, interactions précoces | échelles, manquants | modalités homogènes et alignées | [1] |
| Tardive | combiner les scores | robuste, lisible | pas d'interaction | modalités peu dépendantes | [1] |
| Concaténation intermédiaire | MLP sur [z_t ; z_s] | peu de paramètres, stable | contribution non contrôlée | peu de données | [1] |
| GMU (porte) | pondération apprise par dimension | adaptative, interprétable, gère l'absence | porte instable si peu de données | une modalité parfois dominante | [4] |
| FiLM | une modalité module l'autre | conditionnement fin | sens du conditionnement à fixer | rôle asymétrique clair | [5] |
| TFN / LMF | produit tensoriel | interactions d'ordre élevé | coût, surapprentissage | beaucoup de données | [2], [3] |
| MCB / MFB | bilinéaire compact | expressif | réglage délicat | données et calcul moyens | [12], [13] |
| Attention croisée | tokens inter-modaux | interactions fines | coût élevé | deux séquences, grand corpus | [6] |
| Goulots | tokens d'échange partagés | coût maîtrisé | perte d'information | longues séquences multimodales | [7] |
| Contrastive | espace commun | recherche et transfert | paires nombreuses requises | paires vérifiées | [8] |
| Graphe | relations explicites | structure métier | construction incertaine | entités et liens vérifiés | [1] |

### 4.1 Choix retenu : porte multimodale vectorielle (GMU)

Justification par les données mesurées :

1. **Peu d'exemples (1 737 à l'entraînement).** Les mécanismes tensoriels, l'attention sur tokens et le contrastif ajoutent des paramètres ou exigent des paires que nous n'avons pas.
2. **Modalité structurée courte.** Ce n'est pas une séquence : l'attention croisée entre deux tokens n'apporte rien de plus qu'une porte.
3. **Informativité inégale.** Le texte est a priori plus informatif. Une porte apprend à quel point faire confiance à chaque branche, dimension par dimension.
4. **Absence d'une modalité.** La porte se force directement vers la modalité présente, sans valeur inventée.
5. **Explicabilité.** La moyenne de la porte donne la part attribuée au texte.

Ce choix est une hypothèse : la fusion tardive et la concaténation restent des références à battre, et le rapport de la tâche 4 dit si elle tient.

O*NET n'est pas une troisième modalité : il sert à construire 23 caractéristiques de similarité.

\newpage

## 5. Architecture et algorithmes

### 5.1 Vue d'ensemble

![Architecture retenue](figures/architecture.png)

### 5.2 Encodeur texte

DistilBERT (`distilbert-base-uncased`) [11] est une version distillée de BERT [15]. Le CV est découpé en au plus 3 fenêtres consécutives de 510 tokens utiles. La représentation h_t ∈ R^768 est la moyenne des états cachés de tous les tokens présents. L'encodeur est gelé ; h_t est donc calculé une fois puis mis en cache.

Projection entraînable : z_t = ReLU(LayerNorm(W_t h_t + b_t)), z_t ∈ R^256.

### 5.3 Encodeur structuré

x_s ∈ R^33 : 10 caractéristiques de profil et 23 similarités O*NET, standardisées avec la moyenne μ et l'écart type σ de l'entraînement : x = (x_s - μ) / σ. Puis un MLP à deux couches (33 → 128 → 256) avec LayerNorm et ReLU donne z_s ∈ R^256.

La similarité avec un grand groupe SOC G est le maximum, sur les métiers de G, du cosinus entre le vecteur TF-IDF du CV et celui du document métier (titre, description, tâches, logiciels).

### 5.4 Fusion

g = σ(W_g [z_t ; z_s] + b_g), avec g ∈ (0,1)^256

z = g ⊙ z_t + (1 - g) ⊙ z_s

Avec les masques de présence m_t, m_s ∈ {0,1} : la représentation d'une modalité absente est annulée avant le calcul de la porte, puis g = 1 si m_s = 0 et g = 0 si m_t = 0. Si les deux manquent, z = 0.

### 5.5 Tête et pertes

La tête est un MLP 256 → 128 → 24. La perte principale est l'entropie croisée pondérée :

L = CE_w(f(z), y) + λ · (CE_w(a_t(z_t), y) + CE_w(a_s(z_s), y)) / 2

où w_c = N / (C · n_c) est calculé sur l'entraînement, a_t et a_s sont des classifieurs linéaires auxiliaires et λ = 0,3. Les têtes auxiliaires obligent chaque branche à rester informative [14].

### 5.6 Modalités manquantes et dropout de modalité

À l'entraînement, chaque modalité de chaque exemple est masquée avec probabilité p = 0,1 ; si les deux le sont, le masque d'origine est conservé [17]. Ainsi le modèle apprend à fonctionner avec une seule modalité, sans jamais recevoir un exemple vide.

### 5.7 Pseudo-algorithme : passe avant

```text
forward(cv_texte, x_s, m_t, m_s):
    h_t <- cache_DistilBERT(cv_texte)        # moyenne sur <= 3 fenêtres
    z_t <- Projection_t(h_t)
    z_s <- MLP_s((x_s - mu) / sigma)
    (m_t, m_s) <- dropout_de_modalité(m_t, m_s)   # entraînement seulement
    z_t <- m_t * z_t ;  z_s <- m_s * z_s
    g <- sigmoid(Wg [z_t ; z_s] + bg)
    g <- 1 si m_s = 0 ;  g <- 0 si m_t = 0
    z <- g * z_t + (1 - g) * z_s
    retourner tête(z)
```

### 5.8 Pseudo-algorithme : entraînement

```text
fixer les graines ; calculer les poids de classes sur train
pour époque = 1 .. E_max:
    pour chaque lot de train (vues augmentées tirées au hasard):
        logits, aux <- forward(lot)
        L <- CE_w(logits, y) + lambda * moyenne(CE_w(aux, y))
        rétropropager ; limiter la norme du gradient à 1
        pas AdamW ; pas du planificateur cosinus avec montée progressive
    évaluer la macro-F1 sur validation
    si elle s'améliore : sauvegarder le meilleur modèle
    sinon si 6 époques sans progrès : arrêter
évaluer le meilleur modèle une seule fois sur test
```

### 5.9 Affinage de l'encodeur

La configuration prévoit un dégel progressif (`unfreeze_last_n`) des dernières couches de DistilBERT avec un taux d'apprentissage séparé de 2·10^-5. Il exige de recalculer les représentations à chaque époque, ce qui est très coûteux sur CPU. Il n'a pas été exécuté ; il est prévu si un GPU est disponible.

## 6. Protocole d'évaluation

| Élément | Choix |
|---|---|
| Métrique principale | macro-F1 (classes déséquilibrées) |
| Métriques secondaires | exactitude, précision et rappel macro, F1 pondéré |
| Références | unimodal texte, unimodal structuré, concaténation, tardive, TF-IDF + régression logistique |
| Sélection | sur validation uniquement |
| Répétitions | 3 graines (42, 43, 44), moyenne et écart type |
| Robustesse | évaluation avec chaque modalité masquée |
| Diagnostic | matrice de confusion, résultats par classe, courbes d'apprentissage |
| Raccourci | TF-IDF avec les mots de la catégorie retirés des CV |

## 7. Plan d'intégration au pipeline

| Étape | Rôle | Suivi |
|---|---|---|
| `features` | cache DistilBERT, vues augmentées pour train | paramètres `model.encoders.text` |
| `tabular_features` | modalité structurée | code et O*NET en dépendances |
| `train` | modèle retenu, arrêt anticipé | MLflow : configuration, courbes, artefacts |
| `evaluate` | test et modalités masquées | `reports/metrics.json`, figures |
| `baselines` | comparaison à 3 graines | `reports/baseline_comparison.json` |

Chaque run MLflow porte le commit Git, l'empreinte des données, l'empreinte de `dvc.lock`, le type de modèle et l'auteur.

## 8. Limites et risques

- La modalité structurée vient du même texte : le gain attendu de la fusion est limité.
- Les CV contiennent souvent l'intitulé du poste, ce qui facilite artificiellement la tâche.
- Aucun attribut protégé n'est annoté : l'équité n'est pas mesurable. Un usage réel exigerait un audit de biais [16] et une anonymisation [18].
- Corpus anglais d'une seule provenance.

## 9. Références

[1] T. Baltrušaitis, C. Ahuja, L.-P. Morency, « Multimodal Machine Learning: A Survey and Taxonomy », IEEE TPAMI, 2019.

[2] A. Zadeh, M. Chen, S. Poria, E. Cambria, L.-P. Morency, « Tensor Fusion Network for Multimodal Sentiment Analysis », EMNLP, 2017.

[3] Z. Liu, Y. Shen, V. Lakshminarasimhan, P. Liang, A. Zadeh, L.-P. Morency, « Efficient Low-rank Multimodal Fusion with Modality-Specific Factors », ACL, 2018.

[4] J. Arevalo, T. Solorio, M. Montes-y-Gómez, F. González, « Gated Multimodal Units for Information Fusion », ICLR Workshop, 2017.

[5] E. Perez, F. Strub, H. de Vries, V. Dumoulin, A. Courville, « FiLM: Visual Reasoning with a General Conditioning Layer », AAAI, 2018.

[6] Y.-H. Tsai, S. Bai, P. Liang, J. Z. Kolter, L.-P. Morency, R. Salakhutdinov, « Multimodal Transformer for Unaligned Multimodal Language Sequences », ACL, 2019.

[7] A. Nagrani, S. Yang, A. Arnab, A. Jansen, C. Schmid, C. Sun, « Attention Bottlenecks for Multimodal Fusion », NeurIPS, 2021.

[8] A. Radford et al., « Learning Transferable Visual Models From Natural Language Supervision », ICML, 2021.

[9] D. Kreuzberger, N. Kühl, S. Hirschl, « Machine Learning Operations (MLOps): Overview, Definition, and Architecture », IEEE Access, 2023.

[10] Documentation officielle de DVC (dvc.org), MLflow (mlflow.org) et GitHub Actions.

[11] V. Sanh, L. Debut, J. Chaumond, T. Wolf, « DistilBERT, a distilled version of BERT », 2019.

[12] A. Fukui, D. H. Park, D. Yang, A. Rohrbach, T. Darrell, M. Rohrbach, « Multimodal Compact Bilinear Pooling », EMNLP, 2016.

[13] Z. Yu, J. Yu, J. Fan, D. Tao, « Multi-modal Factorized Bilinear Pooling with Co-Attention Learning », ICCV, 2017.

[14] W. Wang, D. Tran, M. Feiszli, « What Makes Training Multi-Modal Classification Networks Hard? », CVPR, 2020.

[15] J. Devlin, M.-W. Chang, K. Lee, K. Toutanova, « BERT: Pre-training of Deep Bidirectional Transformers », NAACL, 2019.

[16] M. Raghavan, S. Barocas, J. Kleinberg, K. Levy, « Mitigating Bias in Algorithmic Hiring », FAT*, 2020.

[17] N. Neverova, C. Wolf, G. Taylor, F. Nebout, « ModDrop: Adaptive Multi-Modal Gesture Recognition », IEEE TPAMI, 2016.

[18] M. De-Arteaga et al., « Bias in Bios: A Case Study of Semantic Representation Bias », FAT*, 2019.
