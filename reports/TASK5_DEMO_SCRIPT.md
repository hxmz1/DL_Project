# Démonstration de la tâche 5 (5 à 10 minutes)

Auteur : Hamza ATAOUI.

## Avant d'enregistrer

Dans le dossier du projet, ouvrir MLflow et garder la page prête :

```powershell
.venv\Scripts\mlflow ui --backend-store-uri ./mlruns
```

Ouvrir aussi `reports/TASK5_REPORT.pdf` et le dossier `reports/task5/`.

## 1. Contexte (1 minute)

- 24 catégories de CV, deux modalités : texte et 33 caractéristiques structurées.
- Trois questions : la fusion est-elle meilleure, est-elle robuste, pourquoi décide-t-elle ?

## 2. Étude Optuna dans MLflow (2 minutes)

- Expérience `task5_optuna` : une exécution `study-<modèle>` par modèle, 40 essais imbriqués chacune.
- Montrer que le budget est identique pour la fusion et les références.
- Montrer `optimization_history.png` et `hyperparameter_importance.png`.
- À dire : le gain en validation ne se retrouve pas entièrement en test.

## 3. Résultats honnêtes (2 minutes)

- Tableau 4.1 du rapport : la fusion gelée ne dépasse pas le texte seul ; TF-IDF fait mieux.
- Tableau 5.2 : affiner le dernier bloc fait passer de 0,47 à 0,74.
- Conclusion : le gel de l'encodeur était le problème ; la modalité structurée est redondante.

## 4. Une explication multimodale commentée (2 minutes)

Dans le rapport, section 7.5, prendre l'exemple ARTS prédit INFORMATION-TECHNOLOGY :

- texte : 0,31 ; structurée : -0,03, donc la décision vient du texte ;
- mots favorables : firewalls, vmware, wireshark ;
- le contenu est informatique : c'est l'étiquette qui est douteuse.

Puis montrer `faithfulness.png` : retirer les mots jugés importants fait chuter la probabilité bien plus vite qu'au hasard.

## 5. Un test de robustesse (2 minutes)

- Montrer `robustness.png`, puis la modalité absente : sans texte, le texte seul tombe à 0,004 ; la fusion à porte reste à 0,362.
- Fautes de frappe sur 20 % des mots : texte seul DistilBERT 0,043, fusion 0,316, TF-IDF 0,463.

## 6. Choix final et limites (1 minute)

- Section 8 du rapport : critères, poids, modèle enregistré `cv-category-classifier`.
- Ce système ne doit pas servir à présélectionner réellement des candidats.
