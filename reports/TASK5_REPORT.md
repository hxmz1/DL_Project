# Tâche 5 - Évaluation approfondie, optimisation et explicabilité

Projet 6 : assistant de présélection de candidatures. Auteur : Hamza ATAOUI.

Version du 23/12/2026. Tous les chiffres sont mesurés sur CPU par les étapes du pipeline ; les fichiers sources sont dans `reports/task5/`.

## 1. Résumé

- **Protocole** : 10 graines par modèle neuronal, intervalle bootstrap à 95 % sur le test, tests de McNemar et de Wilcoxon.
- **Optimisation** : 40 essais Optuna pour chacun des 6 modèles, sur la validation seulement.
- **Résultat principal** : avec l'encodeur DistilBERT gelé, la fusion à porte (macro-F1 test 0,458 ± 0,017) ne dépasse ni le texte seul (0,463 ± 0,025) ni la concaténation (0,478 ± 0,012). La référence TF-IDF atteint 0,614.
- **Encodeur affiné** : affiner le seul dernier bloc de DistilBERT porte le texte seul à **0,741 ± 0,008** et la fusion à **0,739 ± 0,006**. Le gel de l'encodeur était le facteur limitant ; la modalité structurée n'apporte alors plus rien.
- **Modèle final** : avec les critères déclarés (performance, robustesse, latence, taille), TF-IDF est retenu ; si seules la performance et la robustesse comptent, la fusion affinée l'emporte.
- **Usage** : le système reste un exercice de classification de CV en 24 catégories. Il ne doit pas servir à décider du sort d'un candidat.

## 2. Protocole d'évaluation

### 2.1 Données et règles

Le découpage de la tâche 4 est conservé : 1 737 CV d'entraînement, 371 de validation, 376 de test, stratifiés et sans doublon entre parties. Trois règles sont appliquées :

- les hyperparamètres et le modèle final sont choisis sur la validation ;
- le test sert à mesurer, jamais à choisir un hyperparamètre ;
- tous les modèles lisent les mêmes partitions, et les statistiques de normalisation viennent de l'entraînement.

La métrique principale est la macro-F1, car les classes sont inégales (BPO : 4 CV en test).

### 2.2 Incertitude et tests

- **Graines** : 10 graines (42 à 51) par variante neuronale. TF-IDF est déterministe : une seule exécution.
- **Intervalle à 95 %** : bootstrap sur les 376 exemples de test (2 000 tirages), qui mesure l'incertitude due à la taille du test.
- **McNemar** : test exact sur les prédictions appariées des deux modèles, pour chaque graine.
- **Wilcoxon** : test apparié sur les 10 macro-F1 par graine.

McNemar et Wilcoxon répondent à deux questions différentes : le premier compare deux modèles entraînés sur les mêmes exemples, le second demande si l'écart résiste au changement de graine.

## 3. Optimisation des hyperparamètres

### 3.1 Méthode et budget

Recherche bayésienne Optuna (échantillonneur TPE, élagage par la médiane après 10 essais de démarrage et 8 époques). Le budget a été fixé avant le lancement : **40 essais par modèle**, identique pour la fusion et toutes les références. La configuration de la tâche 4 est toujours l'un des essais. Chaque essai est une exécution MLflow imbriquée (expérience `task5_optuna`). Le script est une étape du pipeline (`dvc repro optimize`).

### 3.2 Espace de recherche

| Paramètre | Domaine | Justification |
|---|---|---|
| taux d'apprentissage des encodeurs | 1e-4 à 1e-2 (log) | couches de projection entraînables |
| taux d'apprentissage de la tête | 1e-4 à 1e-2 (log) | réglé séparément des encodeurs |
| taux d'apprentissage de la fusion | 1e-4 à 1e-2 (log) | porte et concaténation seulement |
| weight decay | 1e-4 à 0,1 (log) | 1 737 exemples : régularisation importante |
| taille de lot | 16, 32, 64 | bruit du gradient |
| dimension commune | 128, 256, 384 | capacité de la fusion |
| dropout des encodeurs et de la tête | 0 à 0,5 | surapprentissage |
| taille cachée de la tête | 64, 128, 256 | capacité |
| modality dropout | 0 à 0,5 | fusions seulement |
| poids des pertes auxiliaires | 0 à 0,6 | fusions seulement |
| TF-IDF : vocabulaire, n-grammes, min_df, sublinear, C | 2 000 à 20 000 ; 1 à 2 ; 1 à 5 ; C de 0,03 à 30 | référence classique |

Le gel de l'encodeur texte n'est pas dans cet espace : affiner DistilBERT coûte environ cent fois plus par essai sur CPU. La stratégie de dégel est donc traitée à part, comme ablation (section 5.2). C'est une limite : les hyperparamètres du modèle affiné ne sont pas optimisés.

### 3.3 Résultats

| Modèle | Essais élagués | Validation, configuration T4 | Validation, meilleur essai | Test après réglage (10 graines) |
|---|---|---|---|---|
| TF-IDF + logistique | 0 / 40 | 0,627 | 0,689 | 0,614 |
| Texte seul | 14 / 40 | 0,489 | 0,540 | 0,463 |
| Structurée seule | 4 / 40 | 0,453 | 0,464 | 0,416 |
| Concaténation | 17 / 40 | 0,462 | 0,533 | 0,478 |
| Fusion tardive | 20 / 40 | 0,482 | 0,509 | 0,454 |
| Fusion à porte | 20 / 40 | 0,461 | 0,496 | 0,458 |

![Historique des essais : valeur de chaque essai terminé et meilleur courant](task5/optimization_history.png)

Les gains de validation ne se retrouvent pas entièrement en test. Pour le texte seul, la validation monte de 0,05 mais le test reste au niveau de la tâche 4 (0,462). Avec 371 exemples de validation, choisir le maximum de 40 essais revient en partie à choisir un tirage favorable.

### 3.4 Importance et sensibilité

![Cinq hyperparamètres les plus importants par modèle (fANOVA)](task5/hyperparameter_importance.png)

| Modèle | Paramètres dominants (part de la variance) |
|---|---|
| TF-IDF | C 0,77 ; n-grammes 0,21 |
| Texte seul | dropout encodeur 0,37 ; dropout tête 0,20 ; taux de la tête 0,13 |
| Concaténation | dropout tête 0,20 ; taux de la tête 0,20 ; weight decay 0,18 |
| Fusion à porte | weight decay 0,21 ; taux encodeurs 0,18 ; taux tête 0,13 ; modality dropout 0,10 |

La dimension commune compte peu (au plus 0,05 pour les modèles neuronaux). Le meilleur C de TF-IDF (28,9) est proche de la borne haute 30 : élargir le domaine pourrait encore changer la valeur de la référence.

## 4. Évaluation sur le test

### 4.1 Comparaison globale

| Modèle | Macro-F1 test (moyenne ± écart type) | IC 95 % | Exactitude | ROC AUC | PR AUC | ECE |
|---|---|---|---|---|---|---|
| Texte seul | 0,463 ± 0,025 | 0,418 - 0,495 | 0,498 | 0,894 | 0,520 | 0,158 |
| Structurée seule | 0,416 ± 0,015 | 0,369 - 0,449 | 0,459 | 0,855 | 0,442 | 0,070 |
| Concaténation | 0,478 ± 0,012 | 0,431 - 0,509 | 0,516 | 0,895 | 0,533 | 0,087 |
| Fusion tardive | 0,454 ± 0,021 | 0,410 - 0,487 | 0,489 | 0,891 | 0,513 | 0,087 |
| Fusion à porte | 0,458 ± 0,017 | 0,414 - 0,489 | 0,495 | 0,891 | 0,512 | 0,097 |
| TF-IDF + logistique | 0,614 | 0,560 - 0,656 | 0,662 | 0,946 | 0,675 | 0,116 |

### 4.2 Tests statistiques

| Fusion à porte contre | Écart moyen de macro-F1 | Wilcoxon p | McNemar p médian | Graines significatives (McNemar, p < 0,05) |
|---|---|---|---|---|
| Texte seul (meilleur unimodal neuronal) | -0,005 | 0,49 | 0,55 | 0 / 10 |
| Concaténation | -0,019 | 0,002 | 0,43 | 2 / 10 |
| Fusion tardive | +0,004 | 0,77 | 0,38 | 1 / 10 |
| TF-IDF | -0,156 | - | < 0,001 | 10 / 10 |

La fusion à porte n'est pas distinguable du texte seul. Elle est un peu moins bonne que la concaténation de façon répétable d'une graine à l'autre (Wilcoxon), mais l'écart est trop petit pour être détecté sur 376 exemples (McNemar). L'hypothèse de la tâche 3 n'est pas confirmée.

### 4.3 Courbes et calibration

![Courbes ROC et précision-rappel en micro-moyenne](task5/roc_pr.png)

![Diagramme de fiabilité (graine 42)](task5/reliability.png)

Les ROC AUC élevées (0,89) avec une macro-F1 proche de 0,46 indiquent que la bonne classe est souvent bien classée sans être première, ce qui est attendu avec 24 catégories proches. Le texte seul gelé est trop confiant (courbe sous la diagonale) ; TF-IDF est au contraire trop prudent. Le diagramme utilise la graine 42, le tableau 4.1 la moyenne des graines.

### 4.4 Par classe

![Matrice de confusion de la fusion à porte (graine 42)](task5/confusion_matrix.png)

- Bien reconnues : CONSTRUCTION (F1 0,85), HR (0,69), CHEF et PUBLIC-RELATIONS (0,67).
- Jamais reconnues : ARTS, BPO, CONSULTANT (F1 0,00). BPO n'a que 4 CV en test ; CONSULTANT est un titre transversal qui se disperse (surtout vers INFORMATION-TECHNOLOGY) ; ARTS est confondu avec TEACHER (7 cas sur 16).
- Confusions attendues : FINANCE et ACCOUNTANT, SALES et BUSINESS-DEVELOPMENT, DIGITAL-MEDIA et PUBLIC-RELATIONS.

### 4.5 Analyse qualitative des erreurs

La fusion à porte commet 189 erreurs sur 376.

| Situation | CV | Exactitude de la fusion |
|---|---|---|
| Les deux modèles unimodaux sont d'accord | 218 | 0,670 |
| Ils sont en désaccord | 158 | 0,260 |

Sur les 189 erreurs, 145 concernent des CV qu'aucun des deux modèles unimodaux ne classe bien : la fusion ne peut pas inventer une information absente des deux entrées. Les 44 autres sont des cas où une modalité avait raison et où la fusion ne l'a pas suivie. La longueur du CV joue peu (exactitude de 0,46 à 0,55 selon le quartile).

Les erreurs les plus confiantes montrent souvent une **étiquette discutable** plutôt qu'une erreur évidente : un CV intitulé « HEALTH COACH » étiqueté ADVOCATE et prédit FITNESS (0,97), « CULINARY ARTS INSTRUCTOR » étiqueté ARTS et prédit CHEF (0,95), « K-12 PRINCIPAL » étiqueté ARTS et prédit TEACHER (0,92). L'étiquette du jeu de données est la catégorie sous laquelle le CV a été collecté, pas une annotation vérifiée.

## 5. Ablations

### 5.1 Un composant à la fois (10 graines, fusion à porte réglée)

| Variante | Macro-F1 test | Écart au modèle complet | Wilcoxon p |
|---|---|---|---|
| Modèle complet | 0,458 ± 0,017 | - | - |
| Sans texte | 0,395 ± 0,017 | -0,064 | 0,002 |
| Sans modalité structurée | 0,469 ± 0,027 | +0,011 | 0,23 |
| Porte remplacée par concaténation | 0,452 ± 0,020 | -0,006 | 0,11 |
| Porte remplacée par fusion tardive | 0,452 ± 0,016 | -0,007 | 0,77 |
| Porte remplacée par attention croisée | 0,449 ± 0,026 | -0,009 | 0,38 |
| Sans modality dropout | 0,475 ± 0,019 | +0,017 | 0,38 |
| Sans pertes auxiliaires | 0,448 ± 0,018 | -0,010 | 0,32 |
| Sans poids de classes | 0,453 ± 0,021 | -0,005 | 0,92 |
| Sans augmentation | 0,464 ± 0,020 | +0,006 | 0,56 |

Les variantes « concaténation » et « fusion tardive » gardent ici les hyperparamètres de la fusion à porte : on change un seul composant. La section 4 compare les modèles réglés chacun pour soi.

**Seul le retrait du texte a un effet établi.** La porte, les pertes auxiliaires, le modality dropout, les poids de classes et l'augmentation peuvent être retirés sans perte mesurable. Le modèle pourrait se réduire au texte seul. Le modality dropout a toutefois un rôle en robustesse (section 6), que la macro-F1 sur données complètes ne voit pas.

### 5.2 Encodeur gelé contre dernier bloc affiné (3 graines)

Les deux branches lisent la même entrée (première fenêtre de 512 tokens, sans augmentation) ; seul le dégel change.

| Modèle | Encodeur gelé, test | Dernier bloc affiné, test | Validation, affiné |
|---|---|---|---|
| Texte seul | 0,473 ± 0,008 | **0,741 ± 0,008** | 0,724 |
| Fusion à porte | 0,423 ± 0,009 | **0,739 ± 0,006** | 0,739 |

C'est l'effet le plus grand de toute l'étude : environ +0,27 à +0,32 de macro-F1, et le modèle neuronal passe devant TF-IDF. Les moyennes de tokens d'un DistilBERT généraliste gelé perdent le vocabulaire précis du métier ; réentraîner un seul bloc suffit à le récupérer. Les runs affinés ont tous atteint la limite de 8 époques : ils ne sont probablement pas au bout de leur apprentissage.

Une fois l'encodeur affiné, la fusion et le texte seul sont au même niveau : la modalité structurée, calculée à partir du même CV, est redondante.

## 6. Robustesse

Les perturbations sont appliquées au test seulement. Sauf mention contraire, les mesures portent sur les modèles à encodeur gelé de la graine 42.

![Macro-F1 selon l'intensité de chaque perturbation](task5/robustness.png)

### 6.1 Modalité absente

| Modèle | Complet | Texte absent 50 % | Texte absent 100 % | Structurée absente 100 % |
|---|---|---|---|---|
| Fusion à porte | 0,454 | 0,404 | 0,362 | 0,425 |
| Concaténation | 0,459 | 0,429 | 0,398 | 0,465 |
| Fusion tardive | 0,467 | 0,431 | 0,383 | 0,472 |
| Texte seul | 0,477 | 0,313 | 0,004 | - |
| Structurée seule | 0,430 | - | - | 0,003 |
| TF-IDF | 0,614 | 0,391 | 0,004 | - |

C'est l'apport réel de la fusion : quand une entrée manque, elle continue avec l'autre, alors qu'un modèle unimodal s'effondre. À 50 % de texte absent, les trois fusions dépassent TF-IDF.

### 6.2 Entrées bruitées

| Perturbation (niveau maximal) | Fusion à porte | Texte ou structurée seuls | TF-IDF |
|---|---|---|---|
| Fautes de frappe sur 20 % des mots | 0,316 | texte 0,043 | 0,463 |
| Texte tronqué à 10 % | 0,423 | texte 0,388 | 0,609 |
| Bruit gaussien, écart type 2 | 0,385 | structurée 0,111 | - |
| Valeurs aberrantes, 25 % | 0,386 | structurée 0,048 | - |

Les fautes de frappe détruisent le texte seul DistilBERT (0,48 à 0,04) bien plus vite que TF-IDF. La troncature a peu d'effet : l'essentiel de l'information est au début du CV, souvent dans le titre. Un bruit tabulaire faible améliore même légèrement les fusions, un effet qui reste dans la variation entre graines.

### 6.3 Modalités contradictoires

Le texte d'un CV est associé aux caractéristiques structurées d'un CV d'une autre catégorie (376 paires).

| Modèle | Suit le texte | Suit la structurée | Ni l'un ni l'autre | Confiance appariée / contradictoire |
|---|---|---|---|---|
| Fusion à porte | 0,372 | 0,138 | 0,489 | 0,59 / 0,46 |
| Concaténation | 0,386 | 0,168 | 0,447 | 0,61 / 0,46 |
| Fusion tardive | 0,327 | 0,122 | 0,551 | 0,60 / 0,39 |

Les trois fusions suivent le texte environ deux à trois fois plus que la structurée. La confiance baisse sur les paires contradictoires, mais aucun mécanisme ne signale le conflit.

### 6.4 Changement de distribution et sous-groupes

En retirant du test les mots qui nomment les catégories (les intitulés de poste) :

| Modèle | Test original | Mots de catégorie retirés |
|---|---|---|
| TF-IDF | 0,614 | 0,415 |
| Texte seul | 0,477 | 0,436 |
| Fusion à porte | 0,454 | 0,405 |
| Concaténation | 0,459 | 0,426 |
| Fusion tardive | 0,467 | 0,443 |
| Structurée seule | 0,430 | 0,393 |

L'avance de TF-IDF tient donc en grande partie aux intitulés de poste : sans eux, elle disparaît. Il faut s'attendre à une forte baisse sur des CV qui ne nomment pas le métier. Cette mesure n'a pas été faite sur les modèles affinés.

Par longueur, les CV courts sont un peu moins bien classés que les longs (fusion 0,440 contre 0,458 ; TF-IDF 0,585 contre 0,631). Le jeu ne contient aucun attribut protégé : aucune analyse d'équité par genre, âge ou origine n'est possible.

## 7. Explicabilité

Les explications portent sur la fusion à porte à encodeur gelé (graine 42), c'est-à-dire l'architecture proposée en tâche 3.

### 7.1 Contribution des modalités : Shapley exact

Avec deux modalités, les quatre coalitions se calculent exactement, en masquant les modalités absentes.

| Coalition | Macro-F1 test |
|---|---|
| Aucune | 0,004 |
| Structurée seule | 0,362 |
| Texte seul | 0,425 |
| Les deux | 0,454 |

Valeurs de Shapley sur la macro-F1 : **texte 0,256, structurée 0,194**. Exemple par exemple, le texte domine dans 60 % des cas. Les contributions sont plus faibles sur les erreurs (0,252 et 0,184) que sur les bonnes réponses (0,385 et 0,295).

![Contribution moyenne de chaque modalité par classe](task5/shapley_by_class.png)

Le texte porte presque tout pour BANKING (0,354 contre 0,045), APPAREL et PUBLIC-RELATIONS. La structurée pèse autant ou plus que le texte pour TEACHER, DIGITAL-MEDIA, DESIGNER, ENGINEERING et ARTS.

### 7.2 Interactions : EMAP

EMAP (Hessel et Lee, 2020) remplace le modèle par sa meilleure approximation additive, sans interaction entre modalités.

| Modèle | Macro-F1 du modèle | Macro-F1 additive | Accord des prédictions |
|---|---|---|---|
| Fusion à porte | 0,454 | 0,452 | 95 % |
| Concaténation | 0,458 | 0,464 | 93 % |

Retirer les interactions ne change presque rien : les fusions se comportent comme une **addition de deux avis**. Cela explique que la porte n'apporte rien de plus qu'une fusion simple.

### 7.3 Importance au sein de chaque modalité

- **Texte** : Integrated Gradients sur les plongements de mots de DistilBERT (référence : jeton `[MASK]`, 12 pas). L'erreur de complétude médiane est de 11 % de l'écart de score.
- **Structurée** : importance par permutation (10 répétitions) sur le test, et Integrated Gradients par exemple.

![Importance par permutation : les caractéristiques structurées les plus utiles](task5/tabular_importance.png)

Les caractéristiques `onet_sim_XX` mesurent la proximité du CV avec un grand groupe de métiers O*NET. Les plus utiles sont Informatique (15), Vente (41), Administration (43), Construction (47) et Gestion (11). Aucune ne domine : la plus forte fait perdre 0,017 point de macro-F1 quand on la mélange, car les caractéristiques sont corrélées et se remplacent. Certaines ont une importance légèrement négative, ce qui correspond à du bruit.

### 7.4 Évaluation des explications

**Fidélité** (20 exemples) : on retire ou on ajoute les éléments dans l'ordre de l'attribution, et on compare à 3 ordres aléatoires. L'aire sous la courbe de probabilité de la classe prédite résume le résultat.

| Test | Ordre de l'attribution | Ordre aléatoire | Sens attendu |
|---|---|---|---|
| Texte, suppression | 0,263 | 0,482 | plus bas est meilleur |
| Texte, insertion | 0,599 | 0,504 | plus haut est meilleur |
| Structurée, suppression | 0,323 | 0,543 | plus bas est meilleur |

![Courbes de suppression et d'insertion](task5/faithfulness.png)

Les attributions font nettement mieux que le hasard dans les trois tests : supprimer 20 % des mots jugés importants fait passer la probabilité de 0,64 à 0,29, contre 0,56 au hasard.

**Contrôle de vraisemblance** (randomisation des poids) : la corrélation de Spearman entre les attributions du vrai modèle et celles d'un modèle aux poids aléatoires est proche de zéro (tête seule -0,02 ; tout le texte 0,01 ; structurée 0,02). Les explications dépendent donc bien de ce que le modèle a appris.

Ces contrôles portent sur 20 exemples : ils écartent des explications sans lien avec le modèle, pas davantage.

### 7.5 Galerie commentée

| Vrai / prédit | φ texte / structurée | Mots favorables | Variables principales | Commentaire |
|---|---|---|---|---|
| BANKING / BANKING | 0,35 / 0,05 | banking, banker, credit, lending | onet 53, onet 17 | Décision portée par le vocabulaire bancaire. |
| CHEF / CHEF | 0,48 / 0,49 | food, chefs, culinary, kitchen | onet 35 (restauration) | Les deux modalités concordent. |
| HR / HR | 0,46 / 0,45 | salary, hris, peoplesoft, payroll | onet 43 (administration) | Concordance, mots précis. |
| AGRICULTURE / AGRICULTURE | 0,43 / 0,48 | ecological, animal, conservation, weed | onet 17, onet 19 (sciences) | Concordance. |
| FITNESS / SALES (erreur) | 0,04 / 0,26 | the, merchandise, budtender, displays | onet 11 et 19 négatives | Le texte n'apporte presque rien ; des mots vides dominent. |
| ARTS / INFORMATION-TECHNOLOGY (erreur) | 0,31 / -0,03 | firewalls, technologies, vmware, wireshark | onet 15 (informatique) | Le contenu du CV est informatique : l'étiquette ARTS est douteuse. |
| BANKING / FINANCE (erreur) | 0,47 / -0,16 | financial, budget, quantitative | onet 11 et 43 négatives | Classes très proches ; la structurée s'oppose à la décision. |
| HEALTHCARE / ADVOCATE (erreur) | 0,40 / 0,12 | epidemiology, physicians, beneficiaries, communicable | onet 29 (santé), onet 21 (social) | Profil mêlant santé et action sociale. |

Les numéros `onet` renvoient aux groupes de métiers O*NET. Les explications font apparaître deux faiblesses : des mots vides parfois jugés importants quand le modèle hésite, et une dépendance forte à quelques mots de métier.

## 8. Choix du modèle final

### 8.1 Critères et mesures

Critères fixés dans `configs/params.yaml` : performance en validation (poids 0,5), robustesse en validation (0,2 : moyenne de texte absent à 50 %, texte tronqué à 50 %, structurée absente à 50 % et bruit tabulaire), latence p95 (0,15) et taille (0,15). La performance et la robustesse sont rapportées au meilleur candidat, la latence et la taille au plus petit. La complexité n'a pas de poids propre : elle est discutée plus bas.

La latence est mesurée de bout en bout sur 60 CV, sur CPU Intel (8 fils d'exécution), sans GPU.

| Candidat | Validation | Robustesse | p50 / p95 (ms) | Taille (Mo) | Score |
|---|---|---|---|---|---|
| TF-IDF + logistique | 0,689 | 0,628 | 0,9 / 1,3 | 1,1 | **0,836** |
| Fusion à porte, bloc affiné | **0,734** | **0,682** | 138 / 153 | 256 | 0,701 |
| Texte seul, bloc affiné | 0,716 | 0,641 | 130 / 147 | 255 | 0,678 |
| Structurée seule | 0,464 | 0,372 | 4,8 / 6,1 | 0,2 | 0,608 |
| Texte seul, gelé | 0,540 | 0,476 | 228 / 345 | 255 | 0,509 |
| Concaténation, gelée | 0,533 | 0,481 | 243 / 365 | 256 | 0,505 |
| Fusion tardive, gelée | 0,509 | 0,485 | 245 / 370 | 254 | 0,489 |
| Fusion à porte, gelée | 0,496 | 0,459 | 246 / 364 | 256 | 0,474 |

La taille d'un modèle texte comprend DistilBERT. Les modèles affinés sont plus rapides que les gelés parce qu'ils lisent une seule fenêtre de 512 tokens au lieu de trois.

### 8.2 Décision

Avec les critères déclarés, le modèle retenu est **TF-IDF + régression logistique**. Il est enregistré dans le registre MLflow sous le nom `cv-category-classifier` (version 2), avec sa configuration, la version des données (`71712f8953af1386`) et ses métriques. Sa macro-F1 de test est 0,614 (IC 95 % : 0,560 à 0,656).

Ce choix dépend des poids. **Si la latence et la taille ne comptent pas, la fusion à porte avec bloc affiné l'emporte** (0,700 contre 0,654 avec les seuls poids de performance et de robustesse). Sa macro-F1 de test est 0,739 sur 3 graines, soit 0,125 de plus que TF-IDF. Il coûte en échange environ 100 fois plus de latence, 230 fois plus de place et 65 fois plus de paramètres. Pour trier un petit volume de CV avec une relecture humaine, où 150 ms ne gênent pas, la version affinée serait le meilleur choix. Entre les deux versions affinées, le texte seul est plus simple et aussi bon en test (0,741).

### 8.3 Compression (bonus)

Quantification dynamique en entiers 8 bits de l'encodeur gelé, mesurée avec la fusion à porte.

| Encodeur | Macro-F1 test | Taille (Mo) | p50 / p95 (ms) |
|---|---|---|---|
| float32 | 0,454 | 253 | 260 / 384 |
| int8 dynamique | 0,380 | 132 | 190 / 269 |

La taille est divisée par deux et la latence baisse d'environ 30 %, mais la macro-F1 perd 0,07. La tête a été entraînée sur les représentations float32 : sans réentraînement sur les représentations quantifiées, ce compromis n'est pas acceptable.

## 9. Limites et travaux suivants

- La robustesse, l'explicabilité et les tests à 10 graines portent sur les modèles à encodeur gelé ; les modèles affinés n'ont que 3 graines et des mesures de robustesse réduites.
- Les hyperparamètres des modèles affinés n'ont pas été optimisés, et 8 époques ne suffisent probablement pas.
- Le choix sur 371 exemples de validation est optimiste, comme le montre l'écart entre validation et test.
- Les étiquettes sont bruitées et plusieurs classes ont très peu d'exemples (BPO, AUTOMOBILE).
- La modalité structurée est dérivée du même CV que le texte : elle ne peut pas apporter d'information nouvelle. Une vraie seconde source (réponses à un questionnaire, résultats de tests) serait nécessaire pour juger la fusion.
- Le modèle dépend des intitulés de poste.

## Annexe - Fiche du modèle (model card)

**Modèle** : `cv-category-classifier` version 2. TF-IDF (5 000 termes, uni et bigrammes, min_df 3, mots vides anglais, sublinear_tf) et régression logistique (C = 28,9, classes pondérées).

**Auteur et date** : Hamza ATAOUI, 23/12/2026.

**Usage prévu** : démonstration pédagogique ; proposer une catégorie de métier parmi 24 pour un CV en anglais, à titre d'aide au rangement, avec vérification humaine.

**Usages exclus** : accepter, refuser, classer ou noter des candidats ; CV dans une autre langue ; documents qui ne sont pas des CV.

**Données** : jeu Kaggle « Resume Dataset » (2 484 CV), référentiel O*NET pour les caractéristiques structurées des autres modèles. Découpage 1 737 / 371 / 376. Empreinte des données : `71712f8953af1386`. L'étiquette est la catégorie de collecte du CV.

**Performance globale (test)** : macro-F1 0,614 (IC 95 % 0,560 - 0,656) ; exactitude 0,662 ; ROC AUC 0,946 ; PR AUC 0,675 ; ECE 0,116 (le modèle est trop prudent).

**Performance par sous-groupe (F1 par classe, test)** :

| Niveau | Classes (F1) |
|---|---|
| 0,75 et plus | CONSTRUCTION 0,89 ; DESIGNER 0,88 ; INFORMATION-TECHNOLOGY 0,80 ; HR 0,78 ; AVIATION 0,75 ; PUBLIC-RELATIONS 0,75 |
| 0,60 à 0,74 | TEACHER 0,74 ; ACCOUNTANT 0,73 ; CHEF 0,73 ; ENGINEERING 0,72 ; BUSINESS-DEVELOPMENT 0,69 ; BANKING 0,65 ; DIGITAL-MEDIA 0,65 ; SALES 0,65 ; FITNESS 0,62 |
| Moins de 0,60 | FINANCE 0,57 ; APPAREL 0,55 ; ADVOCATE 0,52 ; CONSULTANT 0,51 ; HEALTHCARE 0,51 ; ARTS 0,42 ; AGRICULTURE 0,40 ; AUTOMOBILE 0,22 (6 CV) ; BPO 0,00 (4 CV) |

Par longueur : CV courts 0,585, CV longs 0,631.

**Robustesse (test)** : fautes de frappe sur 20 % des mots 0,463 ; texte tronqué à 10 % 0,609 ; texte absent à 50 % 0,391 ; texte absent 0,004 (aucun repli possible) ; intitulés de catégorie retirés 0,415.

**Limites** : dépendance aux intitulés de poste ; vocabulaire figé à l'entraînement ; anglais seulement ; classes rares non apprises ; le modèle répond toujours par une des 24 catégories, même hors sujet.

**Risques et biais** : le modèle reproduit le vocabulaire du corpus et peut défavoriser les parcours atypiques, les reconversions et les CV qui emploient d'autres mots pour le même métier. Le jeu ne contient pas d'attribut protégé, donc l'absence de biais n'a pas pu être vérifiée. Des mots du CV peuvent indiquer indirectement le genre, l'âge ou l'origine. Toute utilisation sur des personnes réelles demanderait un audit d'équité et le respect de la réglementation applicable au recrutement et aux données personnelles.
