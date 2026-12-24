# Assistant de présélection de candidatures : rapport final

Module Deep Learning, projet multimodal (projet 6), Université SESAME, A.U. 2026-2027.

Auteur : Hamza ATAOUI. Enseignante : Aroua Hedhili. Version du 23/12/2026.

Dépôt : [github.com/hxmz1/DL_Project](https://github.com/hxmz1/DL_Project).

## Résumé

Ce projet construit, évalue et déploie un système qui propose l'une de 24 catégories de métiers pour un CV en anglais, à partir de deux modalités : le texte du CV et 33 caractéristiques structurées. La chaîne complète va des données brutes au service surveillé : pipeline DVC, suivi MLflow, optimisation, évaluation statistique, explicabilité, API, conteneurs, surveillance de la dérive et boucle de réentraînement.

Les résultats principaux sont les suivants.

- La première architecture, une fusion à porte sur un encodeur DistilBERT gelé, n'a pas tenu son hypothèse : 0,458 de macro-F1 en test, pas mieux que le texte seul, et nettement sous une référence TF-IDF (0,614).
- Le facteur limitant était le gel de l'encodeur. Affiner le seul dernier bloc porte la fusion à **0,739**.
- La modalité structurée, dérivée du même CV, n'ajoute pas d'information quand le texte est bon ; elle sert de repli quand le texte manque.
- Le modèle servi reproduit exactement le modèle de recherche (écart nul sur 747 CV), répond en 183 ms (médiane, CPU) et signale une dérive de vocabulaire dès 2 % de mots nouveaux.
- Sur une dérive simulée, la boucle de réentraînement fait passer la macro-F1 sur données dérivées de 0,468 à 0,663 sans perte sur données propres.

Ce système est un exercice pédagogique. Il ne doit pas servir à accepter, refuser ou classer des personnes.

\newpage

## 1. Introduction

### 1.1 Le problème

Une équipe de recrutement reçoit des CV de formats libres et doit d'abord les orienter vers la bonne famille de métiers, avant toute lecture attentive. Cette orientation est répétitive, mais une erreur a un coût : un CV mal rangé peut ne jamais être lu par la personne qui recrute pour le bon poste. Le projet étudie jusqu'où un modèle peut aider à ce rangement, et ce qu'il faut mettre autour de lui pour qu'il reste utilisable et contrôlable.

La tâche supervisée est une classification à 24 classes. Elle a été choisie parce que les données disponibles portent une étiquette de catégorie ; elles ne contiennent ni décision de recrutement, ni performance en poste, ni résultat de test. Le système ne peut donc rien dire de la qualité d'une candidature, et ce rapport ne le prétend nulle part.

### 1.2 Les enjeux

Trois enjeux orientent les choix techniques.

- **Impact sur les personnes.** Le recrutement est un domaine à risque élevé. Une aide au rangement peut facilement glisser vers un filtre. Les limites d'usage sont donc écrites dans l'interface, l'API et la fiche du modèle.
- **Peu de données et peu de calcul.** Le corpus compte 2 484 CV et tout le projet a été exécuté sur un processeur, sans GPU. Les architectures gourmandes en exemples ou en calcul sont hors de portée.
- **Reproductibilité.** Un tiers doit pouvoir reconstruire les données, réentraîner et redéployer. Cela impose des données versionnées, des étapes déclarées et un modèle chargé depuis un registre.

### 1.3 Pourquoi la multimodalité

Un CV contient du texte libre et, implicitement, des faits mesurables : années d'expérience, niveau de diplôme, nombre de compétences, proximité avec des métiers connus. La fiche du projet proposait de combiner ces deux vues. L'intérêt attendu était double : améliorer la classification en ajoutant un référentiel de métiers extérieur au corpus (O*NET), et continuer à fonctionner lorsqu'une des deux entrées manque.

Il faut dire dès maintenant la limite de ce montage : les caractéristiques structurées sont calculées à partir du même CV que le texte. Elles ne constituent pas une source indépendante. Une grande partie de ce rapport mesure ce que cette multimodalité apporte réellement, et la réponse est plus modeste que l'hypothèse de départ.

### 1.4 Démarche et plan

Le projet s'est déroulé en six tâches successives sur un même dépôt : étude des sources (T1), collecte et préparation (T2), pipeline DataOps et étude de la fusion (T3), modèles et entraînement (T4), évaluation approfondie et explicabilité (T5), déploiement et surveillance (T6). Ce rapport les consolide par thème plutôt que par tâche : les données (section 2), l'architecture du système (3), le choix de la fusion (4), les modèles (5), leur évaluation (6), leur mise en service (7), l'IA responsable (8) et le bilan (9).

## 2. Données

### 2.1 Sources et licences

| Source | Contenu | Volume | Licence |
|---|---|---|---|
| Kaggle « Resume Dataset » (S. Bhawal), collecté sur livecareer.com | CV en texte et HTML, catégorie | 2 484 CV, 24 catégories | CC0 déclarée par le déposant |
| Base O*NET (USDOL/ETA) | métiers, descriptions, tâches, compétences | 1 016 métiers, 4 fichiers | CC BY 4.0, attribution obligatoire |

La licence CC0 est celle affichée par la personne qui a déposé le jeu ; les CV venant d'un site tiers, les droits sur le contenu d'origine ne sont pas garantis. Ce projet utilise des informations de la base O*NET du U.S. Department of Labor, Employment and Training Administration, sous licence CC BY 4.0 ; les données ont été transformées et l'organisme n'a ni approuvé ni testé ces modifications.

La fiche du projet évoquait des « résultats de tests ». Aucune des sources n'en contient, et aucun n'a été inventé. Aucune donnée synthétique n'a été ajoutée à l'apprentissage des modèles évalués ; les seules données synthétiques sont les fixtures de test, plus, en section 7, un vocabulaire ajouté artificiellement pour simuler une dérive.

### 2.2 Collecte

Les fichiers bruts (`Resume.csv` et quatre fichiers O*NET) sont copiés sans modification dans `data/raw/` et suivis par DVC. L'empreinte SHA-256 du CSV Kaggle est enregistrée, ce qui permet de vérifier qu'une autre personne travaille sur le même fichier. Les fichiers ne sont pas placés dans Git : ils contiennent des données sur des personnes.

### 2.3 Préparation

La préparation est volontairement minimale pour le texte : les espaces sont normalisés et la casse conservée. Un nettoyage agressif aurait supprimé des indices utiles (noms de logiciels, sigles) et l'encodeur pré-entraîné sait traiter un texte naturel.

La modalité structurée comporte 33 valeurs :

- 10 caractéristiques de profil calculées par règles : années d'expérience (à partir des dates et des mentions « N years »), niveau de diplôme, nombre de compétences, de sections, de mots, de périodes datées, de certifications, de nombres, de termes d'encadrement, longueur moyenne des mots ;
- 23 similarités avec les grands groupes de métiers O*NET. Chaque métier est décrit par son titre, sa description, ses tâches et ses logiciels ; la similarité avec un groupe est le maximum, sur ses métiers, du cosinus entre le vecteur TF-IDF du CV et celui du métier. Le vocabulaire TF-IDF est appris sur O*NET seulement.

Ces règles sont approximatives. L'expérience estimée à partir des dates, par exemple, confond une période d'études et une période de travail. Elles ont l'avantage d'être lisibles, ce qui sert ensuite à l'explication.

Aucune relation vérifiée n'existe entre un CV et un métier O*NET. O*NET est donc un référentiel de connaissances, jamais une vérité sur une personne.

### 2.4 Découpage et fuites

Le découpage est stratifié, 70/15/15 avec la graine 42 : 1 737 CV d'entraînement, 371 de validation, 376 de test. Les CV au texte identique après normalisation forment un groupe qui reste entier dans une seule partie. Les statistiques apprises (standardisation, poids de classes, seuils) ne voient jamais le test.

### 2.5 Ce que les données imposent

| Mesure | Valeur | Conséquence pour la conception |
|---|---|---|
| Exemples d'entraînement | 1 737 | encodeur pré-entraîné, fusion légère |
| Longueur d'un CV, médiane et 90e percentile | 757 et 1 179 mots | plusieurs fenêtres de tokens, ou troncature assumée |
| Plus petite et plus grande classe à l'entraînement | 15 et 84 CV | pondération des classes, macro-F1 |
| CV au texte vide | 1 | un masque de présence est nécessaire |
| CV avec adresse électronique ou téléphone | 19 et 34 (motifs) | données potentiellement personnelles |

La métrique principale est la macro-F1 : chaque famille de métiers compte autant, qu'elle contienne 4 ou 18 CV de test. L'exactitude, la précision, le rappel et les courbes complètent la lecture.

### 2.6 Qualité et contrôles

Le pipeline arrête l'exécution si le schéma est faux, si des identifiants manquent ou sont dupliqués, si une catégorie est vide, si les codes O*NET sont inconnus, si un candidat n'a pas exactement un vecteur numérique, ou si deux parties du découpage se recouvrent. Les longueurs aberrantes sont signalées sans être supprimées. Ces règles sont testées avec des fixtures valides et volontairement corrompues. La data card, en annexe B, résume les volumes, les traitements et les biais.

## 3. Architecture DataOps et MLOps

### 3.1 Vue d'ensemble

![Le système complet, de la collecte au réentraînement](figures/system.png)

Le système suit un cycle : les données sont versionnées et contrôlées, les modèles entraînés et tracés, un paquet vérifié est enregistré dans un registre, une API charge la version désignée par un alias, et la surveillance déclenche une inspection puis, si nécessaire, un nouvel entraînement.

### 3.2 Le pipeline de données et d'entraînement

![Étapes du pipeline DVC des tâches 3 et 4](figures/pipeline.png)

Toutes les étapes sont déclarées dans `dvc.yaml`. DVC ne rejoue que celles dont le code, les données ou les paramètres ont changé, et `dvc.lock` enregistre l'empreinte de chaque entrée et sortie. Les paramètres ont une source unique, `configs/params.yaml`.

| Groupe d'étapes | Rôle |
|---|---|
| ingestion, validation, prétraitement | lire, contrôler et normaliser les sources |
| découpage, caractéristiques, représentations | construire les deux modalités et mettre DistilBERT en cache |
| entraînement, évaluation, références | tâche 4 |
| optimisation, évaluation finale, robustesse, explications, affinage, sélection | tâche 5 |
| `package_model`, `drift_scenario`, `retrain` | tâche 6 |

### 3.3 Outils et justification

| Besoin | Outil | Pourquoi | Écarté |
|---|---|---|---|
| Données et pipeline | DVC | étapes déclaratives, cache par empreinte, s'ajoute à Git | Airflow : serveur inutile à cette échelle |
| Expériences et registre | MLflow | paramètres, courbes, artefacts, versions et alias | service hébergé : envoi de données à un tiers |
| Optimisation | Optuna | TPE, élagage, intégration simple | grille : trop coûteuse |
| API | FastAPI et Pydantic | validation déclarative, documentation générée | Flask : validation à écrire à la main |
| Interface | Streamlit | quelques dizaines de lignes, appelle l'API | interface sur mesure |
| Conteneurs | Docker et Compose | même environnement partout, une commande | orchestrateur de production |
| Surveillance | Prometheus et Grafana | standard, alertes déclaratives | journal seul : pas d'alerte |
| Dérive | détecteurs maison et Evidently | seuils calibrés ; rapport lisible | outil unique non calibré |

### 3.4 Traçabilité

Chaque exécution MLflow porte le commit Git, l'empreinte des données, celle de `dvc.lock` et l'auteur. Chaque version du modèle enregistré porte de plus l'empreinte du paquet et la date d'entraînement. On peut donc partir d'une réponse de l'API, qui contient `model_version`, et remonter au code et aux données.

### 3.5 Intégration continue

Le workflow GitHub Actions a quatre travaux : le lint et les tests avec un pipeline réduit sur des CV synthétiques ; la vérification de la définition DVC ; la construction de l'image, son test par appel à `/health` et `/predict`, puis sa publication dans le registre de conteneurs GitHub ; et le déploiement de l'image publiée par Compose. Les données et le vrai modèle ne sont pas accessibles à la CI : elle teste l'image avec un petit modèle aléatoire. Elle prouve que le service se construit et répond, pas que le modèle est bon ; cette seconde preuve est apportée par le test de non-régression exécuté localement.

## 4. État de l'art de la fusion et choix de l'approche

### 4.1 Niveaux de fusion

Soit deux modalités de représentations h_t (texte) et h_s (structurée).

**Fusion précoce.** Les entrées sont concaténées avant un modèle unique. Les interactions sont apprenables dès la première couche, mais les modalités doivent être compatibles en échelle et en dimension, et l'absence d'une modalité n'a pas de traitement naturel [1].

**Fusion tardive.** Un modèle par modalité produit des scores qui sont ensuite combinés. Elle tolère bien une modalité absente et reste lisible, mais ne modélise aucune interaction entre représentations [1].

**Fusion intermédiaire.** Chaque modalité est encodée dans un espace latent, puis les représentations sont combinées et la décision apprise de bout en bout. C'est la famille la plus variée.

### 4.2 Mécanismes

La **concaténation** suivie d'un réseau dense est simple et efficace quand les données sont rares ; les interactions restent implicites. Les **portes** (Gated Multimodal Unit) apprennent, dimension par dimension, la part de chaque modalité [4]. La **modulation** (FiLM) fait produire à une modalité des coefficients appliqués à l'autre [5], ce qui suppose un rôle asymétrique clair. La **fusion tensorielle** calcule le produit externe des représentations, donc toutes les interactions [2], et sa version de faible rang en réduit le coût [3] ; les variantes **bilinéaires compactes** poursuivent le même but [12, 13]. L'**attention croisée** fait interroger les tokens d'une modalité par ceux de l'autre [6] ; les **goulots d'attention** limitent ces échanges à quelques tokens partagés [7]. L'**alignement contrastif** rapproche les paires correspondantes mais exige de nombreuses paires fiables [8].

### 4.3 Difficultés propres au projet

- **Hétérogénéité** : un long texte et un vecteur de 33 nombres n'ont ni la même dimension ni la même densité d'information.
- **Alignement** : sans paires vérifiées, un alignement appris reflète surtout le vocabulaire.
- **Modalités manquantes** : elles doivent être signalées par un masque, et non remplacées par des zéros interprétés comme des valeurs.
- **Déséquilibre entre modalités** : la plus informative peut monopoliser le gradient [14].
- **Coût** : le matériel disponible est un processeur.

### 4.4 Comparaison et choix

| Approche | Avantages | Limites | Adaptée ici ? |
|---|---|---|---|
| Précoce | simple | échelles, manquants | non |
| Tardive | robuste, lisible | pas d'interaction | référence |
| Concaténation intermédiaire | stable, peu de paramètres | contribution non contrôlée | référence |
| Porte (GMU) | adaptative, gère l'absence | instable avec peu de données | retenue en T3 |
| FiLM | conditionnement fin | sens à fixer | peu justifié |
| Tensorielle, bilinéaire | interactions riches | surapprentissage | non |
| Attention croisée | interactions fines | coût, deux séquences attendues | variante testée en ablation |
| Contrastive | espace commun | paires vérifiées nécessaires | non |

La porte a été retenue en tâche 3 pour cinq raisons : peu d'exemples ; modalité structurée courte, qui n'est pas une séquence ; informativité inégale des deux entrées ; gestion directe d'une modalité absente ; et lisibilité de la valeur de la porte. Ce choix était une hypothèse, avec la concaténation et la fusion tardive comme références à battre. Les sections 5 et 6 montrent qu'elle n'a pas été confirmée dans la première configuration, et pourquoi elle a finalement peu d'importance.

## 5. Modèles, entraînement et résultats

### 5.1 Architecture

![Architecture de la fusion à porte](figures/architecture.png)

**Branche texte.** DistilBERT [11], version distillée de BERT [15]. En configuration gelée, le CV est découpé en au plus 3 fenêtres de 510 tokens, et la représentation est la moyenne des états cachés, calculée une fois puis mise en cache. Une projection (couche linéaire, normalisation, ReLU) donne z_t.

**Branche structurée.** Les 33 valeurs sont standardisées avec la moyenne et l'écart type de l'entraînement, puis passées dans un réseau à deux couches qui donne z_s.

**Fusion.** La porte g = σ(W [z_t ; z_s] + b) produit z = g ⊙ z_t + (1 − g) ⊙ z_s. Si une modalité est absente, sa représentation est annulée et g est forcé vers l'autre.

**Perte.** Entropie croisée pondérée par classe, plus des pertes auxiliaires par modalité qui obligent chaque branche à rester informative. À l'entraînement, un dropout de modalité masque parfois une entrée, sans jamais masquer les deux [17].

### 5.2 Modèles comparés

| Modèle | Modalités | Fusion |
|---|---|---|
| TF-IDF et régression logistique | texte | référence classique |
| Texte seul | texte | aucune |
| Structurée seule | structurée | aucune |
| Concaténation | les deux | intermédiaire simple |
| Fusion tardive | les deux | moyenne des logits |
| Fusion à porte | les deux | porte vectorielle |

Toutes les variantes partagent le découpage, la tête, l'optimiseur et les graines. Seuls les modalités et le module de fusion changent, par configuration.

### 5.3 Entraînement

AdamW, planificateur à montée linéaire puis cosinus, arrêt anticipé sur la macro-F1 de validation, écrêtage du gradient. La boucle vérifie par des tests unitaires qu'une modalité absente n'a aucun effet, que chaque fusion peut surapprendre un lot, et que deux entraînements avec la même graine donnent le même résultat.

### 5.4 Premiers résultats (tâche 4)

| Modèle | Macro-F1 test (3 graines) | Exactitude |
|---|---|---|
| TF-IDF et régression logistique | 0,581 | 0,625 |
| Texte seul | 0,462 ± 0,022 | 0,491 |
| Concaténation | 0,452 ± 0,016 | 0,486 |
| Fusion tardive | 0,436 ± 0,022 | 0,475 |
| Fusion à porte | 0,435 ± 0,030 | 0,475 |
| Structurée seule | 0,406 ± 0,002 | 0,448 |

![Macro-F1 de test des premiers modèles](figures/comparaison_macro_f1.png)

Aucune fusion ne dépassait le texte seul, et une méthode classique faisait nettement mieux que tous les réseaux. C'est le résultat le plus instructif du projet : il a évité de présenter l'architecture proposée comme un succès et a désigné ce qu'il fallait tester ensuite.

![Courbes d'apprentissage de la fusion à porte, graine 42](figures/courbes_fusion-retenue.png)

La macro-F1 d'entraînement plafonnait vers 0,6 : avec des représentations gelées, les couches supérieures ne pouvaient pas apprendre davantage. Il y avait à la fois un sous-apprentissage et un surapprentissage modéré de la tête.

### 5.5 Optimisation des hyperparamètres

Recherche bayésienne avec Optuna (échantillonneur TPE, élagage par la médiane), sur la validation seulement. Le budget a été fixé avant le lancement : 40 essais pour chacun des 6 modèles, afin de ne pas comparer un modèle réglé à des références non réglées. La configuration de la tâche 4 est toujours l'un des essais. L'espace couvre les taux d'apprentissage des encodeurs, de la fusion et de la tête, la décroissance, la taille de lot, la dimension commune, les dropouts, le dropout de modalité et le poids des pertes auxiliaires.

| Modèle | Validation, configuration T4 | Validation, meilleur essai | Test après réglage (10 graines) |
|---|---|---|---|
| TF-IDF | 0,627 | 0,689 | 0,614 |
| Texte seul | 0,489 | 0,540 | 0,463 |
| Structurée seule | 0,453 | 0,464 | 0,416 |
| Concaténation | 0,462 | 0,533 | 0,478 |
| Fusion tardive | 0,482 | 0,509 | 0,454 |
| Fusion à porte | 0,461 | 0,496 | 0,458 |

![Historique des essais Optuna](task5/optimization_history.png)

![Importance des hyperparamètres (fANOVA)](task5/hyperparameter_importance.png)

Les gains de validation ne se retrouvent pas entièrement en test. Choisir le maximum de 40 essais sur 371 exemples revient en partie à choisir un tirage favorable. Pour TF-IDF, le paramètre de régularisation C explique l'essentiel de la variance ; pour les réseaux, ce sont les dropouts, le taux de la tête et la décroissance. La dimension commune compte très peu.

## 6. Évaluation approfondie, robustesse et explicabilité

### 6.1 Protocole

Dix graines par réseau, intervalle de confiance à 95 % par bootstrap de 2 000 tirages sur les 376 CV de test, test de McNemar sur les prédictions appariées et test de Wilcoxon sur les 10 scores par graine. Les hyperparamètres et le modèle final sont choisis sur la validation ; le test ne sert qu'à mesurer.

### 6.2 Comparaison

| Modèle (encodeur gelé) | Macro-F1 test | IC 95 % | ROC AUC | ECE |
|---|---|---|---|---|
| Texte seul | 0,463 ± 0,025 | 0,418 - 0,495 | 0,894 | 0,158 |
| Structurée seule | 0,416 ± 0,015 | 0,369 - 0,449 | 0,855 | 0,070 |
| Concaténation | 0,478 ± 0,012 | 0,431 - 0,509 | 0,895 | 0,087 |
| Fusion tardive | 0,454 ± 0,021 | 0,410 - 0,487 | 0,891 | 0,087 |
| Fusion à porte | 0,458 ± 0,017 | 0,414 - 0,489 | 0,891 | 0,097 |
| TF-IDF | 0,614 | 0,560 - 0,656 | 0,946 | 0,116 |

La fusion à porte n'est pas distinguable du texte seul (Wilcoxon p = 0,49 ; aucune graine significative au test de McNemar). Elle est légèrement mais régulièrement moins bonne que la concaténation (p = 0,002), sans que l'écart soit détectable sur 376 exemples. TF-IDF la dépasse sur les 10 graines.

![Courbes ROC et précision-rappel](task5/roc_pr.png)

![Diagramme de fiabilité](task5/reliability.png)

Des ROC AUC proches de 0,89 avec une macro-F1 proche de 0,46 indiquent que la bonne classe est souvent bien placée sans être première. Le texte seul gelé est trop confiant ; TF-IDF est au contraire trop prudent.

### 6.3 Résultats par classe et erreurs

![Matrice de confusion de la fusion à porte gelée](task5/confusion_matrix.png)

CONSTRUCTION, HR, CHEF et PUBLIC-RELATIONS sont bien reconnues ; ARTS, BPO et CONSULTANT jamais. BPO n'a que 4 CV de test ; CONSULTANT est un titre transversal qui se disperse vers les métiers informatiques ; ARTS est confondu avec TEACHER.

Quand les deux modèles unimodaux sont d'accord, la fusion est exacte 67 fois sur 100 ; quand ils sont en désaccord, 26 fois. Sur 189 erreurs, 145 portent sur des CV qu'aucun des deux ne classe bien : la fusion ne peut pas inventer une information absente de ses entrées. Les erreurs les plus confiantes révèlent souvent une étiquette discutable : un « HEALTH COACH » étiqueté ADVOCATE et prédit FITNESS, un « CULINARY ARTS INSTRUCTOR » étiqueté ARTS et prédit CHEF. L'étiquette est la catégorie sous laquelle le CV a été collecté, pas une annotation vérifiée.

### 6.4 Ablations et effet de l'affinage

| Variante (10 graines) | Macro-F1 test | Écart au modèle complet | Wilcoxon p |
|---|---|---|---|
| Modèle complet | 0,458 ± 0,017 | - | - |
| Sans texte | 0,395 ± 0,017 | −0,064 | 0,002 |
| Sans structurée | 0,469 ± 0,027 | +0,011 | 0,23 |
| Concaténation à la place de la porte | 0,452 ± 0,020 | −0,006 | 0,11 |
| Fusion tardive à la place de la porte | 0,452 ± 0,016 | −0,007 | 0,77 |
| Attention croisée à la place de la porte | 0,449 ± 0,026 | −0,009 | 0,38 |
| Sans dropout de modalité | 0,475 ± 0,019 | +0,017 | 0,38 |
| Sans pertes auxiliaires | 0,448 ± 0,018 | −0,010 | 0,32 |
| Sans poids de classes | 0,453 ± 0,021 | −0,005 | 0,92 |
| Sans augmentation | 0,464 ± 0,020 | +0,006 | 0,56 |

Seul le retrait du texte a un effet établi. L'expérience décisive porte sur l'encodeur :

| Modèle (3 graines, même entrée de 512 tokens) | Encodeur gelé | Dernier bloc affiné |
|---|---|---|
| Texte seul | 0,473 ± 0,008 | **0,741 ± 0,008** |
| Fusion à porte | 0,423 ± 0,009 | **0,739 ± 0,006** |

L'effet, environ +0,3 de macro-F1, dépasse de loin tous les autres. La moyenne des tokens d'un DistilBERT généraliste gelé perd le vocabulaire précis des métiers ; réentraîner un seul bloc suffit à le récupérer. Une fois l'encodeur affiné, le texte seul et la fusion sont au même niveau : la modalité structurée est redondante.

### 6.5 Robustesse

![Macro-F1 selon l'intensité de chaque perturbation](task5/robustness.png)

| Modèle | Complet | Texte absent 100 % | Fautes de frappe 20 % | Intitulés de métier retirés |
|---|---|---|---|---|
| Fusion à porte | 0,454 | 0,362 | 0,316 | 0,405 |
| Texte seul | 0,477 | 0,004 | 0,043 | 0,436 |
| TF-IDF | 0,614 | 0,004 | 0,463 | 0,415 |

C'est là que la fusion apporte quelque chose : quand une entrée manque ou se dégrade fortement, elle continue avec l'autre. L'avance de TF-IDF tient en grande partie aux intitulés de poste, qui disparaissent quand on les retire. Lorsqu'on associe le texte d'un CV aux variables d'un CV d'une autre catégorie, les fusions suivent le texte deux à trois fois plus souvent, et leur confiance baisse, mais aucun mécanisme ne signale le conflit.

### 6.6 Explicabilité

**Contribution des modalités.** Avec deux modalités, les valeurs de Shapley se calculent exactement à partir des quatre combinaisons. Sur la macro-F1 : texte 0,256, structurée 0,194.

![Contribution de chaque modalité par catégorie](task5/shapley_by_class.png)

Le texte porte presque tout pour BANKING ; la structurée pèse autant ou plus pour TEACHER, DESIGNER ou ENGINEERING. La projection EMAP [19], qui retire toute interaction entre modalités, donne 0,452 contre 0,454 pour le modèle : la fusion se comporte comme une addition de deux avis, ce qui explique que la porte n'apporte rien de plus qu'une fusion simple.

**À l'intérieur des modalités.** Integrated Gradients sur les plongements des mots [20] et importance par permutation des variables. Les similarités avec les métiers informatiques, de vente et d'administration sont les variables les plus utiles, sans qu'aucune ne domine.

**Vérification des explications.** Retirer les mots jugés importants fait chuter la probabilité bien plus vite que retirer des mots au hasard (aire 0,263 contre 0,482). Avec des poids aléatoires, les attributions n'ont plus de corrélation avec les précédentes, ce qui montre qu'elles dépendent de ce que le modèle a appris [21].

![Courbes de suppression et d'insertion](task5/faithfulness.png)

Un exemple montre l'intérêt de l'explication : un CV étiqueté ARTS est prédit INFORMATION-TECHNOLOGY à cause des mots « firewalls », « vmware » et « wireshark ». Le contenu est informatique ; c'est l'étiquette qui est douteuse.

### 6.7 Choix du modèle

La tâche 5 a déclaré à l'avance quatre critères : performance en validation (poids 0,5), robustesse (0,2), latence (0,15) et taille (0,15). Avec ces poids, TF-IDF l'emporte (score 0,836 contre 0,701 pour la fusion affinée). Si la latence et la taille ne comptent pas, la fusion affinée gagne.

La tâche 6 change le contexte : elle exige une API à deux modalités dont une peut être absente. TF-IDF ne lit que le texte et ne peut pas répondre à cette exigence. **Le modèle déployé est donc la fusion à porte avec le dernier bloc affiné.** Ce n'est pas la révision d'un résultat : c'est une contrainte nouvelle, explicitement prise en compte. Elle coûte environ 100 fois plus de latence et 230 fois plus de place que TF-IDF, et apporte +0,125 de macro-F1 en test et un repli quand le texte manque.

Une quantification 8 bits de l'encodeur gelé divisait la taille par deux mais coûtait 0,07 de macro-F1 ; elle n'est pas utilisée.

### 6.8 Analyse du modèle déployé

Les analyses détaillées de la tâche 5 portaient sur les modèles à encodeur gelé. Le modèle déployé a donc été analysé à son tour sur le test (375 CV, sans le CV vide), avec la graine 42 qui est la version servie.

**Calibration et abstention.** L'erreur de calibration attendue (ECE) est de 0,038 : la confiance annoncée est proche de la fréquence de réussite. On peut donc s'en servir pour demander une relecture.

| Confiance minimale | Part des CV traités | Exactitude sur ces CV |
|---|---|---|
| aucune | 100 % | 0,787 |
| 0,5 | 86 % | 0,873 |
| 0,7 | 75 % | 0,914 |
| 0,9 | 50 % | 0,947 |

Avec un seuil de 0,7, un quart des CV serait renvoyé à une personne et le reste serait rangé correctement plus de neuf fois sur dix sur ce jeu. L'API renvoie la confiance mais n'applique pas de seuil : ce choix revient à l'utilisateur du service et devrait être fixé sur la validation, pas sur ce tableau.

**Robustesse.**

| Condition appliquée au test | Macro-F1 |
|---|---|
| Entrées complètes | 0,741 |
| Modalité structurée absente | 0,736 |
| Modalité texte absente | 0,389 |
| Fautes de frappe sur 5 %, 10 % et 20 % des mots | 0,724 ; 0,730 ; 0,680 |
| Texte réduit à 50 %, 25 % et 10 % | 0,733 ; 0,704 ; 0,661 |

L'affinage change nettement le tableau de la tâche 5. Avec 20 % de mots mal orthographiés, le modèle déployé garde 0,68 quand le texte seul gelé tombait à 0,04 et TF-IDF à 0,46. Couper le texte à 10 % de ses mots ne coûte que 0,08 : la catégorie se lit dans le début du CV. Sans texte, la modalité structurée seule donne 0,39, soit un repli réel mais faible. Sans les variables structurées, la perte est de 0,005 : la redondance est confirmée sur le modèle servi.

**Par catégorie.**

![Matrice de confusion du modèle déployé](task6/served_confusion.png)

| Niveau de F1 en test | Catégories (F1, nombre de CV) |
|---|---|
| 0,90 et plus | ACCOUNTANT 1,00 (17) ; CONSTRUCTION 0,97 (17) ; FINANCE 0,97 (17) ; HR 0,97 (17) ; CONSULTANT 0,95 (18) ; DESIGNER 0,94 (16) ; ENGINEERING 0,94 (17) ; TEACHER 0,93 (16) ; BUSINESS-DEVELOPMENT 0,92 (17) |
| 0,70 à 0,89 | SALES 0,88 (18) ; CHEF 0,83 (17) ; INFORMATION-TECHNOLOGY 0,82 (18) ; DIGITAL-MEDIA 0,80 (15) ; AVIATION 0,79 (19) ; HEALTHCARE 0,74 (18) |
| moins de 0,70 | ADVOCATE 0,69 (17) ; FITNESS 0,69 (17) ; AGRICULTURE 0,63 (10) ; ARTS 0,61 (16) ; PUBLIC-RELATIONS 0,56 (16) ; BANKING 0,50 (18) ; APPAREL 0,46 (14) ; AUTOMOBILE 0,18 (6) ; BPO 0,00 (4) |

La moyenne cache des écarts considérables. Pour BPO et AUTOMOBILE, le modèle est inutilisable ; ce sont les classes les moins représentées, et l'interface ne le signale pas. CONSULTANT, jamais reconnu avec l'encodeur gelé, atteint 0,95 après affinage.

## 7. Déploiement, surveillance et réentraînement

### 7.1 Empaquetage

Le modèle est exporté au format MLflow « pyfunc ». Le paquet est autonome : encodeur avec son dernier bloc affiné, tokenizer, tête, statistiques de standardisation, référentiel O*NET et référence de dérive. Au démarrage, rien n'est téléchargé.

Le prétraitement à l'inférence réutilise les modules du pipeline : la normalisation des espaces de `src/preprocessing` et la fonction `build_feature_table` qui a construit la table d'entraînement. Deux contrôles bloquent l'enregistrement en cas d'écart.

| Contrôle sur les 747 CV de validation et de test | Résultat |
|---|---|
| Écart maximal entre variables calculées au service et à l'entraînement | 0 |
| Écart maximal de probabilité entre modèle empaqueté et code de recherche | 0 |
| Macro-F1 de validation et de test du paquet | 0,734 et 0,739 |

Le test de non-régression a d'abord échoué sur un seul CV, celui dont le texte est vide : le chemin de recherche ne masquait pas les modalités absentes. Sans ce contrôle strict, la différence serait passée inaperçue.

L'API charge la version désignée par l'alias `champion` du registre, jamais un fichier indiqué à la main.

### 7.2 API

| Point d'accès | Rôle |
|---|---|
| `POST /predict` | catégorie, confiance, trois catégories les plus probables, avertissements, version, modalités utilisées et absentes, latence, identifiant de requête |
| `POST /explain` | contribution de Shapley de chaque modalité, mots et variables les plus influents |
| `POST /feedback` | bonne catégorie d'une requête passée, pour mesurer la qualité réelle |
| `GET /health` | état du service et version chargée |
| `GET /model-info` | date d'entraînement, commit, données, métriques, variables attendues, fiche du modèle |
| `GET /metrics` | métriques Prometheus |

Exemple de réponse :

```text
{"prediction": "CHEF", "confidence": 0.98,
 "top": [{"label": "CHEF", "probability": 0.98},
         {"label": "CONSTRUCTION", "probability": 0.003},
         {"label": "FINANCE", "probability": 0.003}],
 "warnings": [], "text_read_share": 1.0,
 "modalities_used": ["text", "tabular"], "missing_modalities": [],
 "structured_source": "derived_from_text",
 "model_version": "cv-fusion:1", "latency_ms": 49.9, "request_id": "fa97905e..."}
```

Les deux modalités sont facultatives, mais pas en même temps. Sans variables structurées, elles sont calculées à partir du texte, comme à l'entraînement, sauf si l'appelant le refuse ; la modalité est alors masquée et signalée. La validation refuse les champs inconnus, les types faux, les textes de plus de 50 000 caractères, les corps de plus de 256 ko et les variables incomplètes. Les messages d'erreur ne renvoient jamais le contenu reçu.

La différence avec l'explication de la tâche 5 est assumée : `/explain` utilise le produit gradient × entrée, un seul passage arrière, au lieu des Integrated Gradients en 12 pas, trop lents pour une requête interactive. Cette méthode est moins fidèle et n'a pas été soumise aux mêmes tests.

La validation des entrées est déclarée dans le schéma de la requête, ce qui produit aussi la documentation interactive de l'API :

```text
class Modalities(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    resume_text: str | None = Field(None, max_length=50_000)
    structured_features: dict[str, float] | None = Field(None, max_length=64)
    derive_structured: bool = True
```

Les tests utilisent le client de test de FastAPI avec un modèle minuscule construit à la volée, sans téléchargement : cas nominal, modalité absente, six formes d'entrée invalide, santé et informations, explication, retour d'étiquette et métriques.

**Interface.** Elle affiche les trois catégories les plus probables et trois avertissements calculés par l'API : confiance inférieure à 0,7, texte qui ne semble pas en anglais, CV plus long que les 512 tokens lus. Elle permet de signaler la bonne catégorie, envoyée à `/feedback`, et donne aux variables structurées des noms lisibles. La détection de l'anglais compte les mots-outils courants (moins de 5 % déclenche l'avertissement, à partir de 30 mots) : un seul CV sur les 2 483 du projet passe sous ce seuil. C'est une heuristique, qui peut se tromper sur un CV anglais fait uniquement de listes.

Deux CV fictifs saisis dans l'interface montrent pourquoi ces avertissements sont utiles. Un CV de développeuse web en français est classé DIGITAL-MEDIA à 30 %. Un CV d'ingénieur logiciel en anglais est classé ENGINEERING à 60 %, avec INFORMATION-TECHNOLOGY en deuxième à 25 %, et le modèle n'en lit que le début. Dans les CV d'entraînement, la classe informatique décrit surtout des profils réseau et support : sur 84, le mot « react » n'apparaît que dans 2 et « node.js » dans aucun.

### 7.3 Performances

100 requêtes par niveau, CV du test, sur le processeur de développement.

| Requêtes simultanées | p50 (ms) | p95 (ms) | Débit (requêtes/s) | Erreurs |
|---|---|---|---|---|
| 1 | 183 | 234 | 5,3 | 0 |
| 4 | 428 | 538 | 9,2 | 0 |
| 8 | 899 | 1 195 | 8,9 | 0 |

Le débit plafonne vers 9 requêtes par seconde : au-delà, les requêtes attendent et la latence augmente linéairement. C'est suffisant pour un usage interne avec relecture humaine, pas pour un traitement de masse, qui demanderait un traitement par lots ou plusieurs instances.

La même mesure a été refaite sur le service en conteneurs, avec la journalisation et la surveillance actives.

| Requêtes simultanées | p50 (ms) | p95 (ms) | Débit (requêtes/s) | Erreurs |
|---|---|---|---|---|
| 1 | 281 | 348 | 3,5 | 0 |
| 4 | 606 | 798 | 6,4 | 0 |
| 8 | 1 209 | 1 527 | 6,5 | 0 |

Sous Docker Desktop, la latence est environ 50 % plus élevée et le débit plus faible que sur le processus lancé directement. Une seconde série a donné des valeurs voisines (p50 de 276 ms avec une requête à la fois). C'est ce tableau qui décrit le service déployé. À huit requêtes simultanées, le p95 dépasse le seuil d'alerte d'une seconde : l'alerte de lenteur est passée en attente pendant l'essai, qui était trop court pour qu'elle se déclenche.

### 7.4 Conteneurs et cible de déploiement

Le `Dockerfile` est en plusieurs étapes : les dépendances sont installées dans une étape de construction puis copiées dans une image Python allégée, avec PyTorch en version processeur, des versions figées et un utilisateur sans privilèges. Le modèle n'est pas dans l'image : il vient du registre, ce qui permet de changer de version sans reconstruire.

`docker compose up` lance le registre MLflow, l'enregistrement du paquet, l'API, l'interface, le moniteur de dérive, Prometheus et Grafana. Les ports sont liés à la machine locale.

La cible choisie est une **machine locale**, acceptée par le sujet. Le modèle et PyTorch demandent environ 1 Go de mémoire, les données sont sensibles et aucun hébergement gratuit ne garantit ces deux points. Un déploiement en ligne demanderait d'abord une authentification, une limitation de débit, du chiffrement et un cadre juridique pour les CV reçus.

| Conteneur | Mémoire observée |
|---|---|
| API | 772 Mio |
| Registre MLflow | 816 Mio |
| Moniteur de dérive | 247 Mio |
| Grafana, interface, Prometheus | 54, 49 et 19 Mio |

L'image de l'API occupe environ 2,1 Go sur disque (445 Mo compressés), principalement à cause de PyTorch et des bibliothèques scientifiques ; celle de l'interface, 0,85 Go. Le premier démarrage a échoué : le script d'enregistrement importait, à travers le code d'entraînement, une bibliothèque de tracé absente de l'image de service. Les tests locaux, exécutés dans l'environnement complet, ne pouvaient pas le voir. L'import a été déplacé, et c'est la raison pour laquelle la CI construit et interroge réellement l'image.

![Interface de démonstration : prédiction et explication d'un CV d'exemple](task6/captures/ui_explain.png)

![Interface de démonstration : les trois catégories les plus probables et la correction](task6/captures/ui.png)

![Registre MLflow : le modèle cv-fusion](task6/captures/mlflow.png)

### 7.5 Surveillance technique

L'API expose le nombre de requêtes par point d'accès et par statut, un histogramme de latence, les classes prédites, les confiances, les modalités absentes et la consommation de mémoire et de processeur. Prometheus les collecte et applique des règles d'alerte : service indisponible, plus de 5 % d'erreurs serveur, p95 au-dessus d'une seconde, et signal de dérive au-dessus de son seuil. Grafana les affiche.

Le journal des requêtes ne contient pas le texte. Il garde l'identifiant aléatoire de la requête, les valeurs numériques dérivées, une projection en 16 dimensions de la représentation du texte, la prédiction et la confiance, pendant 30 jours.

### 7.6 Surveillance du modèle

| Signal | Modalité | Méthode |
|---|---|---|
| Part de variables en dérive | structurée | test de Kolmogorov-Smirnov par variable, correction de Bonferroni |
| AUC d'un classifieur de domaine | texte | une régression logistique essaie de distinguer production et référence sur les représentations projetées [22] |
| Part de mots inconnus | texte | mots absents d'au moins 3 CV d'entraînement |
| PSI des classes prédites et KS des confiances | prédictions | comparaison à la validation |
| Taux de modalités absentes | les deux | proportion sur la fenêtre |
| Macro-F1 et exactitude réelles | sortie | sur les requêtes qui ont reçu une étiquette |

La référence des variables structurées vient de l'entraînement. Celle des représentations et des sorties vient de la validation : un encodeur affiné se comporte différemment sur les exemples qu'il a appris, et l'utiliser comme référence créerait une fausse dérive.

**Seuils.** Ils ne sont pas choisis à la main. Pour chaque statistique, 200 fenêtres de 100 CV sont tirées dans des données non dérivées et jamais apprises (le test), et le seuil est le 99e centile. Une fenêtre normale déclenche donc une fausse alerte environ une fois sur cent par signal. Pour le taux de modalités absentes, un plancher de 10 % évite d'alerter sur une seule requête.

Cette calibration utilise le test ; le scénario qui suit est tiré du même ensemble et ne constitue donc pas une mesure indépendante du taux de fausses alertes.

### 7.7 Scénario de dérive

Un flux de production est simulé en 10 fenêtres de 100 CV. À partir de la quatrième, une part croissante des mots est remplacée par un vocabulaire absent du corpus (« kubernetes », « genai », « lakehouse », « telehealth »...), de 2 % à 60 %. Les bonnes catégories sont connues, ce qui simule des étiquettes arrivant après coup.

![Signaux de dérive et qualité au fil des fenêtres](task6/drift_scenario.png)

| Fenêtre | Mots nouveaux | Macro-F1 | Signaux en alerte |
|---|---|---|---|
| 1 à 3 | 0 % | 0,77 à 0,80 | aucun |
| 4 et 5 | 2 % et 5 % | 0,70 et 0,71 | mots inconnus |
| 6 | 10 % | 0,69 | mots inconnus, classifieur de domaine, structurée, classes prédites |
| 7 | 20 % | 0,62 | les mêmes, plus les confiances |
| 8 à 10 | 35 à 60 % | 0,50 à 0,17 | tous |

La détection intervient dès la première fenêtre dérivée, grâce à la part de mots inconnus ; les autres signaux suivent à 10 %. Aucune fausse alerte sur les trois premières fenêtres. Deux précautions de lecture : la dérive simulée est exactement du type que la part de mots inconnus sait voir, et un changement de sujet utilisant des mots connus serait détecté plus tard. Par ailleurs, les premières fenêtres sont trop peu nombreuses pour estimer un taux de fausses alertes.

**Rejeu sur le service déployé.** Le même scénario a été envoyé à l'API en conteneurs. Le moniteur a produit les mêmes alertes, fenêtre par fenêtre, que le calcul hors ligne, et Prometheus a déclenché l'alerte de dérive pour cinq signaux.

![Tableau de bord Grafana pendant le rejeu du scénario de dérive](task6/captures/grafana.png)

![Alertes Prometheus à la fin du scénario](task6/captures/prometheus.png)

Un incident utile s'est produit pendant le premier essai de charge : les CV envoyés venaient du début du fichier de test, qui est trié par catégorie, donc de six métiers seulement. Le moniteur a signalé une dérive des classes prédites. Ce n'était pas une fausse alerte, la distribution des demandes avait réellement changé ; c'est l'essai de charge qui a été corrigé pour mélanger les CV. Cela rappelle qu'une alerte demande une inspection avant tout réentraînement.

Le rapport Evidently (`reports/task6/evidently_drift.html`) détaille la dérive variable par variable entre la première et la dernière fenêtre.

### 7.8 Boucle de réentraînement

La boucle suit six étapes : alerte, inspection, collecte et étiquetage de nouveaux CV, versionnement et entraînement d'un challenger, comparaison, promotion conditionnelle. Elle est implémentée par l'étape DVC `retrain`, avec des nouvelles données simulées : 600 CV d'entraînement réécrits avec 35 % de mots nouveaux, ajoutés à l'entraînement.

La promotion exige que le challenger ne soit pas moins bon sur le test propre et gagne au moins 0,02 sur un jeu dérivé que ni l'un ni l'autre n'a vu.

| Modèle | Macro-F1, test propre | Macro-F1, test dérivé |
|---|---|---|
| Champion | 0,741 | 0,468 |
| Challenger | 0,751 | 0,663 |
| Gain | +0,010 | +0,195 |

Les critères sont remplis et le challenger a été promu dans le registre par le script. Comme les nouvelles données sont artificielles, l'alias `champion` a ensuite été remis sur le modèle d'origine : on ne met pas en service un modèle entraîné sur un jargon inventé. Le gain sur le test propre, faible, ne doit pas être interprété : une seule graine a été entraînée.

Deux points restent manuels, volontairement : la décision de réentraîner après une alerte, et l'étiquetage. Le journal ne gardant pas le texte, les nouveaux CV doivent venir d'une collecte avec consentement.

### 7.9 Stratégie de test

Les tests suivent les familles proposées par la grille de maturité de Breck et al. [23] : données, modèle, infrastructure et surveillance.

| Famille | Ce qui est vérifié |
|---|---|
| Données | schéma, manquants, doublons, plages, fuites entre parties, cohérence entre modalités |
| Modèle | formes de sortie, masques de présence, surapprentissage d'un lot, reproductibilité |
| Statistiques | bootstrap, McNemar, Shapley et EMAP sur des cas connus |
| Cohérence entraînement / service | mêmes variables, mêmes probabilités |
| API | cas nominal, modalité manquante, entrées invalides, absence d'écho du texte |
| Surveillance | pas d'alerte sans dérive, alertes avec dérive, journal sans texte, purge |
| Image | `/health` et `/predict` dans la CI |

Ce qui n'est pas testé : la montée en charge prolongée, la reprise après panne d'un conteneur, la sécurité réseau et le contenu des tableaux de bord.

### 7.10 Coûts et maintenance

Le paquet du modèle pèse environ 265 Mo, presque entièrement DistilBERT. Aucun service payant n'est utilisé. La maintenance comprend le suivi des alertes, l'étiquetage périodique d'un échantillon pour mesurer la qualité réelle, la mise à jour des versions figées et la purge, automatique, du journal. La dette technique la plus visible [10] est la dépendance à des versions précises de bibliothèques et à un corpus unique.

## 8. IA responsable

### 8.1 Risques

| Risque | Conséquence | Mesure | Ce qui reste |
|---|---|---|---|
| Usage comme filtre de candidats | décision injuste | avertissements, fiche du modèle | rien ne l'empêche techniquement |
| Erreur de catégorie | candidature non lue | confiance renvoyée, relecture humaine | 21 % d'erreurs en test |
| Biais du corpus | parcours atypiques défavorisés | limite documentée | non mesurable |
| Indices indirects (genre, âge, origine) | discrimination indirecte | nom non demandé, texte non conservé | le modèle lit le texte complet |
| Bourrage de mots-clés | catégorie manipulée | explication par mots | pas de détection |
| Dérive | perte silencieuse | alertes, réentraînement | qualité réelle connue seulement avec des étiquettes |
| Retours falsifiés | réentraînement dégradé | comparaison sur jeu propre | retours non authentifiés |

### 8.2 Biais

Le corpus est en anglais, issu d'un seul site d'exemples de CV. Aucun attribut protégé n'est annoté : l'équité entre groupes ne peut pas être mesurée, ce qui n'est pas la preuve qu'elle est assurée. Un modèle de CV apprend des associations entre vocabulaire et métier qui peuvent refléter des stéréotypes [16, 18]. La seule analyse par sous-groupe possible porte sur la longueur : les CV courts sont un peu moins bien classés que les longs.

### 8.3 Données personnelles

| Question | Réponse |
|---|---|
| Données traitées | texte du CV (identité, coordonnées et parcours possibles) |
| Finalité | proposer une catégorie et surveiller le modèle |
| Conservation | texte : aucune ; valeurs dérivées : 30 jours puis suppression automatique |
| Minimisation | pas de nom demandé, pas de journal d'accès, erreurs sans contenu |
| Protection | ports locaux, conteneurs sans privilèges, données hors Git |

Les valeurs dérivées sont pseudonymisées, pas anonymes : un rapprochement avec un CV connu reste envisageable.

La **loi organique tunisienne n° 2004-63** du 27 juillet 2004 impose, pour un usage réel, une finalité déclarée, le consentement, des formalités auprès de l'Instance nationale de protection des données personnelles, les droits d'accès, de rectification et d'opposition, une conservation limitée et un encadrement des transferts à l'étranger. Le **RGPD** demande de plus une base légale, une analyse d'impact pour les traitements à risque et reconnaît le droit de ne pas faire l'objet d'une décision exclusivement automatisée (article 22). Le règlement européen sur l'IA classe les systèmes de tri de candidatures parmi les systèmes à haut risque. Ce projet ne remplit pas ces obligations et ne doit pas traiter de candidatures réelles.

### 8.4 Ce qu'il faut dire aux utilisateurs

Le résultat est une suggestion de rangement et non une évaluation de la personne. Il porte sur des CV en anglais, peut être faux avec assurance et ne lit que les 512 premiers tokens, soit à peu près la première page.

## 9. Bilan critique, limites et perspectives

### 9.1 Ce qui a été appris

- **Mesurer contre une référence simple.** Sans TF-IDF, une macro-F1 de 0,46 aurait pu passer pour acceptable.
- **Chercher le facteur limitant avant de raffiner l'architecture.** Quatre variantes de fusion, des centaines d'essais Optuna : moins d'un centième de différence. Dégeler un bloc : trois dixièmes.
- **Une modalité dérivée d'une autre n'est pas une seconde source.** Elle aide à la robustesse, pas à la performance.
- **Les tests stricts trouvent de vraies erreurs.** La non-régression à écart nul a révélé un masque manquant.
- **Le déploiement change les critères.** Le modèle retenu en tâche 5 ne pouvait pas répondre au cahier des charges de la tâche 6.

### 9.2 Limites

- Un seul découpage et un seul corpus ; étiquettes bruitées ; classes rares non apprises.
- Les modèles affinés n'ont que 3 graines, leurs hyperparamètres n'ont pas été optimisés et ils n'avaient pas fini d'apprendre à 8 époques.
- Les explications détaillées (Shapley global, EMAP, tests de fidélité) portent sur le modèle à encodeur gelé, pas sur le modèle déployé.
- Le modèle ne lit que 512 tokens alors que la majorité des CV sont plus longs.
- Il dépend des intitulés de poste et répond toujours par une des 24 catégories, même pour un texte hors sujet.
- La dérive et les nouvelles données du réentraînement sont simulées.
- Le service n'a ni authentification ni limitation de débit ; la CI teste l'image avec un modèle factice.

### 9.3 Perspectives

1. Constituer une vraie seconde modalité, indépendante du texte : réponses à un questionnaire ou résultats de tests.
2. Affiner davantage de blocs sur GPU et lire les CV entiers par fenêtres.
3. Ajouter une option « je ne sais pas » avec un seuil de confiance calibré.
4. Refaire les tests d'explication sur le modèle déployé.
5. Mesurer les biais avec des CV appariés qui ne diffèrent que par des indices de genre ou d'origine.
6. Ajouter authentification, chiffrement et un traitement par lots avant tout déploiement en ligne.

### 9.4 Répartition du travail

Le sujet prévoit un binôme. Ce projet a été réalisé par un seul étudiant, Hamza ATAOUI, responsable de l'ensemble des tâches.

\newpage

## Annexe A - Fiche du modèle (model card)

| Champ | Contenu |
|---|---|
| Nom et version | `cv-fusion`, alias `champion` |
| Architecture | DistilBERT, dernier bloc affiné ; fusion à porte avec 33 variables structurées |
| Usage prévu | démonstration pédagogique ; proposer une catégorie parmi 24, avec vérification humaine |
| Usages exclus | accepter, refuser, classer ou noter des candidats ; autres langues ; autres documents |
| Données d'entraînement | 1 737 CV (Kaggle), référentiel O*NET |
| Performance | macro-F1 : validation 0,734, test 0,739 ; exactitude test 0,785 |
| Conditions de déploiement | Compose en local, CPU, p50 183 ms, environ 9 requêtes/s, sans authentification |
| Surveillance | fenêtre de 100 requêtes, seuils au 99e centile, journal de 30 jours |
| Limites | 512 tokens, intitulés de poste, classes rares, vocabulaire nouveau |
| Risques | biais non mesurés, indices indirects, usage détourné en filtre |

## Annexe B - Data card

| Champ | Contenu |
|---|---|
| Sources | Kaggle Resume Dataset (CC0 déclarée), O*NET (CC BY 4.0) |
| Volume et découpage | 2 484 CV ; 1 737 / 371 / 376, stratifié, sans doublon entre parties |
| Traitements | espaces normalisés ; 33 variables par règles et similarité TF-IDF ; standardisation sur l'entraînement |
| Augmentations | synonymes, suppression, échange et insertion de mots ; bruit sur le numérique (entraînement seulement) |
| Biais connus | anglais, un seul site, étiquettes non vérifiées, aucun attribut protégé |
| En production | texte non conservé ; valeurs dérivées conservées 30 jours |

## Annexe C - Guide de reproduction

Prérequis : Python 3.11, Git, Docker Desktop, environ 10 Go libres.

```text
git clone https://github.com/hxmz1/DL_Project
cd DL_Project
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
dvc pull                      # données (accès au remote requis)
dvc repro package_model       # données, modèles, paquet vérifié
docker compose up --build     # service complet
```

Sans accès au remote, placer les fichiers bruts aux emplacements indiqués dans le README. La reconstruction complète des tâches 4 et 5 prend plusieurs heures sur processeur.

```text
python -m pytest -q
python scripts/load_test.py --url http://localhost:8010
python scripts/simulate_drift.py --url http://localhost:8010
dvc repro retrain
```

Interfaces : http://localhost:8510 (démonstration), http://localhost:8010/docs (API), http://localhost:5010 (MLflow), http://localhost:3010 (Grafana).

## Annexe D - Références

[1] T. Baltrušaitis, C. Ahuja, L.-P. Morency, « Multimodal Machine Learning: A Survey and Taxonomy », IEEE TPAMI, 2019.

[2] A. Zadeh et al., « Tensor Fusion Network for Multimodal Sentiment Analysis », EMNLP, 2017.

[3] Z. Liu et al., « Efficient Low-rank Multimodal Fusion with Modality-Specific Factors », ACL, 2018.

[4] J. Arevalo et al., « Gated Multimodal Units for Information Fusion », ICLR Workshop, 2017.

[5] E. Perez et al., « FiLM: Visual Reasoning with a General Conditioning Layer », AAAI, 2018.

[6] Y.-H. Tsai et al., « Multimodal Transformer for Unaligned Multimodal Language Sequences », ACL, 2019.

[7] A. Nagrani et al., « Attention Bottlenecks for Multimodal Fusion », NeurIPS, 2021.

[8] A. Radford et al., « Learning Transferable Visual Models From Natural Language Supervision », ICML, 2021.

[9] D. Kreuzberger, N. Kühl, S. Hirschl, « Machine Learning Operations (MLOps): Overview, Definition, and Architecture », IEEE Access, 2023.

[10] D. Sculley et al., « Hidden Technical Debt in Machine Learning Systems », NeurIPS, 2015.

[11] V. Sanh et al., « DistilBERT, a distilled version of BERT », 2019.

[12] A. Fukui et al., « Multimodal Compact Bilinear Pooling », EMNLP, 2016.

[13] Z. Yu et al., « Multi-modal Factorized Bilinear Pooling with Co-Attention Learning », ICCV, 2017.

[14] W. Wang, D. Tran, M. Feiszli, « What Makes Training Multi-Modal Classification Networks Hard? », CVPR, 2020.

[15] J. Devlin et al., « BERT: Pre-training of Deep Bidirectional Transformers », NAACL, 2019.

[16] M. Raghavan et al., « Mitigating Bias in Algorithmic Hiring », FAT*, 2020.

[17] N. Neverova et al., « ModDrop: Adaptive Multi-Modal Gesture Recognition », IEEE TPAMI, 2016.

[18] M. De-Arteaga et al., « Bias in Bios », FAT*, 2019.

[19] J. Hessel, L. Lee, « Does my multimodal model learn cross-modal interactions? », EMNLP, 2020.

[20] M. Sundararajan, A. Taly, Q. Yan, « Axiomatic Attribution for Deep Networks », ICML, 2017.

[21] J. Adebayo et al., « Sanity Checks for Saliency Maps », NeurIPS, 2018.

[22] S. Rabanser, S. Günnemann, Z. Lipton, « Failing Loudly: An Empirical Study of Methods for Detecting Dataset Shift », NeurIPS, 2019.

[23] E. Breck et al., « The ML Test Score: A Rubric for ML Production Readiness », IEEE Big Data, 2017.

[24] M. Mitchell et al., « Model Cards for Model Reporting », FAT*, 2019.

[25] T. Gebru et al., « Datasheets for Datasets », Communications of the ACM, 2021.
