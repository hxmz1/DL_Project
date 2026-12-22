| Model | Modalities | Test macro-F1 | Test accuracy | Val macro-F1 | Trainable params | s/epoch |
|---|---|---|---|---|---|---|
| tfidf-logreg | text | 0.581 ± 0.000 | 0.625 ± 0.000 | 0.627 ± 0.000 | - | - |
| unimodal-texte | text | 0.462 ± 0.022 | 0.491 ± 0.030 | 0.491 ± 0.011 | 233624 | 0.2 |
| unimodal-tabulaire | tabular | 0.406 ± 0.002 | 0.448 ± 0.005 | 0.441 ± 0.008 | 74392 | 0.2 |
| fusion-simple-concat | text + tabular | 0.452 ± 0.016 | 0.486 ± 0.013 | 0.474 ± 0.010 | 415944 | 0.4 |
| fusion-simple-late | text + tabular | 0.436 ± 0.022 | 0.475 ± 0.019 | 0.479 ± 0.007 | 308016 | 0.3 |
| fusion-retenue | text + tabular | 0.435 ± 0.030 | 0.475 ± 0.027 | 0.462 ± 0.005 | 415432 | 0.4 |
