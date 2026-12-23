# Fiche du modèle `cv-fusion` (model card)

Auteur : Hamza ATAOUI. Mise à jour : 23/12/2026 (tâche 6).

## Le modèle servi

Fusion à porte de deux modalités : texte du CV (DistilBERT, dernier bloc affiné, 512 premiers tokens) et 33 caractéristiques structurées dérivées du texte (profil et similarités O*NET). Enregistré dans le registre MLflow sous `cv-fusion`, chargé par l'alias `champion`.

La tâche 5 avait retenu TF-IDF avec des poids favorisant la latence et la taille. La tâche 6 exige une API à deux modalités dont une peut manquer : TF-IDF n'en lit qu'une. La fusion affinée est donc servie ; elle est aussi meilleure en test (0,739 contre 0,614) et en robustesse, au prix d'environ 180 ms et 256 Mo.

## Usage prévu et exclu

- Prévu : démonstration pédagogique ; proposer l'une de 24 catégories de métier pour un CV en anglais, avec vérification humaine.
- Exclu : accepter, refuser, classer ou noter des candidats ; autres langues ; documents qui ne sont pas des CV.

## Performances

| Jeu | Macro-F1 | Exactitude |
|---|---|---|
| Validation (371 CV) | 0,734 | - |
| Test (376 CV) | 0,739 | 0,785 |

Sur 3 graines (tâche 5) : 0,739 ± 0,006. Les sorties du modèle empaqueté sont identiques à celles du modèle de recherche sur 747 CV (écart maximal 0).

## Conditions de déploiement

- `docker compose up` sur une machine locale ; ports liés à 127.0.0.1, sans authentification : ne pas exposer tel quel sur un réseau.
- CPU seul. Une requête à la fois : p50 183 ms, p95 234 ms. Débit maximal mesuré : environ 9 requêtes par seconde.
- Entrée limitée à 50 000 caractères ; seuls les 512 premiers tokens sont lus par le modèle.
- Modalité absente : masquée, et signalée dans la réponse. Si le texte est fourni sans variables structurées, elles sont calculées à partir du texte.

## Surveillance

Fenêtre glissante de 100 requêtes. Seuils : 99e centile de chaque statistique sur des fenêtres non dérivées.

| Signal | Seuil |
|---|---|
| Part de mots inconnus | 4,4 % |
| AUC du classifieur de domaine (texte) | 0,568 |
| Part de variables structurées en dérive (KS, correction de Bonferroni) | 9,1 % |
| PSI des classes prédites | 0,43 |
| Statistique KS des confiances | 0,187 |
| Taux de modalité absente | 10 % |

Une alerte demande une inspection ; elle ne déclenche pas seule un changement de modèle.

## Limites et risques

- Étiquettes bruitées (catégorie de collecte), classes rares (BPO : 4 CV en test).
- Vocabulaire nouveau : à 35 % de mots remplacés, la macro-F1 tombe vers 0,50.
- Répond toujours par une des 24 catégories, même hors sujet.
- Aucun attribut protégé dans les données : l'absence de biais n'a pas pu être vérifiée.

Voir aussi : [analyse des risques et données personnelles](RESPONSIBLE_AI.md), [data card](data_card.md), [fiche du modèle TF-IDF de la tâche 5](TASK5_REPORT.md).
