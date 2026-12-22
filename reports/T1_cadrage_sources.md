# Tâche 1 - Cadrage et note sur les sources

Projet 6 : assistant de présélection de candidatures. Aucun énoncé distinct des tâches 1 et 2 n'ayant été fourni, ce document couvre ce que demande la fiche projet : problème, modalités, sources et points de vigilance.

## Problème

Aider un recruteur à orienter un CV vers une famille de métiers. La tâche supervisée retenue est une classification à 24 classes (la colonne `Category` du corpus Kaggle). Le système est une aide à l'orientation : il ne doit ni classer des personnes entre elles, ni accepter ou refuser une candidature.

## Modalités

| Modalité | Contenu | Origine |
|---|---|---|
| Texte | CV libre (`Resume_str`) | Kaggle |
| Numérique structurée | 10 caractéristiques de profil (années d'expérience, niveau de diplôme, nombre de compétences, etc.) et 23 similarités avec les grands groupes métiers O*NET | dérivées du texte du CV et de O*NET |

La fiche projet cite des « résultats de tests » : aucune des sources n'en contient. Aucun résultat de test n'a été inventé. La modalité structurée est dérivée du même CV que le texte : elle apporte une autre représentation, pas une information indépendante.

## Sources

| Source | Version | Licence | Adresse |
|---|---|---|---|
| Kaggle « Resume Dataset » (S. Bhawal), collecté sur livecareer.com | version 1 | CC0 : domaine public (déclarée par le déposant) | [page Kaggle](https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset) |
| Base O*NET (USDOL/ETA) | fichiers fournis ; numéro de version non inscrit dans les fichiers | CC BY 4.0, attribution obligatoire | [licence O*NET](https://www.onetcenter.org/license_db.html) |

Pages consultées le 22/12/2026. La licence CC0 est celle affichée par le déposant Kaggle ; les CV provenant d'un site tiers, les droits sur le contenu d'origine ne sont pas garantis. Pour O*NET, la version courante en ligne à cette date est la 31.1, ce qui ne prouve pas que les fichiers du projet en proviennent.

Attribution : ce projet utilise des informations de la base O*NET du U.S. Department of Labor, Employment and Training Administration (USDOL/ETA), sous licence CC BY 4.0. O*NET est une marque de l'USDOL/ETA. Les données ont été transformées par ce projet ; l'USDOL/ETA n'a ni approuvé ni testé ces modifications.

## Métriques

Métrique principale : macro-F1, car les classes sont déséquilibrées (de 15 à 84 CV par classe à l'entraînement) et chaque famille de métiers compte autant. Métriques secondaires : exactitude, précision et rappel macro, F1 pondéré.

## Points de vigilance : biais et explicabilité

- Les CV peuvent contenir des indices sur le genre, l'âge, l'origine ou des coordonnées. Aucun attribut protégé n'est annoté : l'équité entre groupes ne peut pas être mesurée avec ces données.
- Le corpus vient d'un seul site d'exemples de CV, en anglais : il ne représente pas un vivier réel de candidats.
- L'intitulé de poste en tête de CV révèle souvent la catégorie (raccourci de classification, mesuré dans le rapport de la tâche 4).
- Explicabilité disponible : caractéristiques numériques lisibles, valeur de la porte de fusion, évaluation avec une modalité masquée.
