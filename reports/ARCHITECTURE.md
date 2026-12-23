# Architecture du système

```mermaid
flowchart LR
    subgraph Collecte
        K[Kaggle Resume Dataset]
        O[O*NET]
    end
    subgraph DataOps["DataOps (DVC)"]
        I[ingestion] --> V[validation] --> P[prétraitement] --> S[découpage]
        S --> F[caractéristiques et représentations]
    end
    subgraph Entraînement
        T[entraînement, Optuna, évaluation] --> B[empaquetage et test de non-régression]
    end
    R[(Registre MLflow<br/>alias champion)]
    subgraph Service["Service (docker compose)"]
        UI[Interface Streamlit] --> API[API FastAPI]
        API --> J[(Journal SQLite<br/>valeurs dérivées)]
        J --> M[Moniteur de dérive]
        API --> PR[Prometheus]
        M --> PR --> G[Grafana et alertes]
    end
    K --> I
    O --> I
    F --> T
    B --> R --> API
    R --> M
    G -. alerte .-> RT[réentraînement : challenger]
    J -. étiquettes reçues .-> RT
    RT -->|promu si meilleur| R
```

| Composant | Rôle | Port local |
|---|---|---|
| `mlflow` | registre de modèles et artefacts | 5010 |
| `register` | enregistre le paquet du modèle puis s'arrête | - |
| `api` | `/predict`, `/explain`, `/feedback`, `/health`, `/model-info`, `/metrics` | 8010 |
| `ui` | interface de démonstration | 8510 |
| `monitor` | dérive sur la fenêtre récente | interne |
| `prometheus` | collecte et règles d'alerte | 9095 |
| `grafana` | tableau de bord | 3010 |

## Boucle de réentraînement

1. Une alerte de dérive est inspectée.
2. Les nouveaux CV sont étiquetés et ajoutés aux données (ici simulés), puis versionnés avec DVC.
3. `dvc repro retrain` entraîne un challenger comme le champion.
4. Champion et challenger sont comparés sur le test propre et sur un jeu dérivé jamais vu.
5. L'alias `champion` change seulement si le challenger n'est pas moins bon sur le premier et gagne au moins 0,02 sur le second. `docker compose restart api monitor` charge la nouvelle version.

Le journal ne garde pas le texte : les CV à réétiqueter doivent venir d'une collecte avec consentement, pas des requêtes.
