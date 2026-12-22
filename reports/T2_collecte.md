# Tâche 2 - Collecte et constitution du jeu multimodal

## Collecte

1. Kaggle : archive du jeu « Resume Dataset », fichier `Resume/Resume.csv` (colonnes `ID`, `Resume_str`, `Resume_html`, `Category`).
2. O*NET : `occupation_data.csv`, `software_skills.csv`, `essential_skills.csv`, `task_statements.csv`.

Les fichiers bruts sont copiés sans modification dans `data/raw/` et versionnés avec DVC (`Resume.csv.dvc`, `onet.dvc`). L'empreinte SHA-256 du CSV Kaggle est `816a7cd985a9a41e3ce8d1e83cb7e1beb1e854a89c1cf1fd0d75494faaa0559d`.

## Volumes mesurés

| Jeu | Lignes | Colonnes |
|---|---|---|
| CV Kaggle | 2 484 | 4 |
| Métiers O*NET | 1 016 | 3 |
| Compétences logicielles | 31 821 | 7 |
| Compétences essentielles | 18 200 | 15 |
| Énoncés de tâches | 18 838 | 8 |

## Appariement des modalités

Chaque ligne du jeu multimodal correspond à un candidat identifié par `ID` :

- texte : `data/processed/splits/{train,validation,test}.csv` ;
- numérique : `data/processed/tabular/{train,validation,test}.csv` (une ligne par `ID`, colonne `has_tabular` pour la présence) ;
- texte encodé : `data/features/{split}.pt` (identifiants, masque de présence, vecteurs).

La cohérence (mêmes identifiants, pas d'étiquette dans les caractéristiques, valeurs finies) est vérifiée par `check_modality_consistency` et testée.

Aucune relation vérifiée n'existe entre un CV Kaggle et un métier O*NET. O*NET sert uniquement de référentiel : la similarité TF-IDF entre le CV et les descriptions de métiers devient une caractéristique, et le TF-IDF est ajusté sur O*NET seulement.

## Données synthétiques

La fiche autorise des CV synthétiques anonymisés. Aucun n'a été ajouté au jeu d'apprentissage. Les seules données synthétiques sont les fixtures de test sous `tests/fixtures/`, clairement identifiées.
