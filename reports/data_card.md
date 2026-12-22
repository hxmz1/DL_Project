# Data card

## Usage prévu

Enseignement : préparation DataOps reproductible et classification multimodale de CV en 24 familles de métiers. Usage interdit : décision automatique de recrutement.

## Sources et licences

| Source | Licence | Remarque |
|---|---|---|
| [Kaggle Resume Dataset](https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset) | CC0 (déclarée par le déposant) | CV d'exemple collectés sur livecareer.com ; droits sur le contenu d'origine non garantis |
| [Base O*NET](https://www.onetcenter.org/license_db.html) | CC BY 4.0 | attribution à l'USDOL/ETA obligatoire ; version non inscrite dans les fichiers |

Empreinte SHA-256 de `Resume.csv` : `816a7cd985a9a41e3ce8d1e83cb7e1beb1e854a89c1cf1fd0d75494faaa0559d`.

## Volumes et découpage

2 484 CV, 24 catégories. Découpage stratifié 70/15/15 avec graine 42 : 1 737 / 371 / 376 CV. Les CV de texte identique après normalisation restent dans la même partie.

| Mesure | Valeur |
|---|---|
| Longueur médiane d'un CV | 757 mots |
| 90e percentile | 1 179 mots |
| Classe la plus petite / la plus grande (entraînement) | 15 / 84 |
| CV au texte vide | 1 |
| CV contenant un motif d'adresse électronique | 19 |
| CV contenant un motif de numéro de téléphone | 34 |

## Prétraitements

- Fichiers bruts jamais modifiés.
- Texte : normalisation des espaces, casse conservée.
- Numérique : caractéristiques calculées par règles, standardisées avec la moyenne et l'écart type de l'entraînement seulement.
- Augmentations (entraînement seulement) : substitution de synonymes, suppression, échange et insertion de mots ; bruit gaussien sur le numérique.
- Valeurs manquantes : masque de présence par modalité.
- Aberrants : longueurs de CV au-delà de 3 écarts interquartiles signalées, lignes conservées.

## Biais et limites

- Corpus en anglais issu d'un seul site, non représentatif.
- Étiquettes correspondant à la catégorie du poste visé sur le site, non vérifiées par un expert.
- Les motifs d'adresses et de numéros ci-dessus peuvent être des exemples fictifs ; ils n'ont pas été vérifiés ni supprimés.
- Aucun attribut protégé annoté : équité non mesurable.
- La modalité numérique est dérivée du texte.
- Les caractéristiques extraites par règles sont approximatives (l'expérience est estimée à partir des dates et des mentions « N years »).
