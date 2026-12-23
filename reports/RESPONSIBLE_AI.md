# IA responsable : risques, biais et données personnelles

## Analyse des risques

| Risque | Conséquence | Mesure en place | Ce qui reste |
|---|---|---|---|
| Usage pour trier ou écarter des candidats | Décision injuste, atteinte à l'accès à l'emploi | Avertissement dans l'interface, la description de l'API et la fiche modèle | Rien n'empêche techniquement cet usage |
| Erreur de catégorie | CV orienté vers la mauvaise équipe, candidature non lue | Confiance renvoyée ; vérification humaine demandée | 21 % d'erreurs en test ; une confiance haute peut être fausse |
| Biais du corpus (un site, en anglais) | Parcours atypiques ou autres formulations défavorisés | Limite documentée | Non mesurable : aucun attribut protégé |
| Indices indirects (nom, genre, âge, origine) | Discrimination indirecte | Le nom n'est pas demandé ; aucune donnée brute conservée | Le texte du CV peut les contenir et le modèle les lit |
| Bourrage de mots-clés | Catégorie manipulée par le candidat | Explication par mots disponible | Pas de détection automatique |
| Dérive (nouveau vocabulaire) | Perte de qualité silencieuse | Détecteurs, alertes, boucle de réentraînement | La qualité réelle n'est connue qu'avec des étiquettes |
| Entrée volumineuse ou malformée | Indisponibilité | Validation stricte, taille limitée | Pas de limitation de débit ni d'authentification |
| Étiquettes de retour fausses ou malveillantes | Réentraînement dégradé | Comparaison champion / challenger sur un jeu propre | Les retours ne sont pas authentifiés |

## Limites à communiquer aux utilisateurs

Le résultat est une suggestion de rangement, pas une évaluation de la personne. Il porte sur des CV en anglais, peut être faux avec assurance, et ne lit que le début d'un long CV.

## Données personnelles

| Question | Réponse |
|---|---|
| Données traitées | Texte du CV envoyé par l'utilisateur (identité, coordonnées, parcours possibles) |
| Finalité | Proposer une catégorie de métier, surveiller le modèle |
| Conservation | Texte : aucune. Valeurs dérivées : 30 jours puis suppression automatique |
| Minimisation | Pas de nom ni d'identifiant de personne ; pas de journal d'accès ; messages d'erreur sans le contenu envoyé |
| Protection | Ports liés à la machine locale, conteneurs sans privilèges root, données d'entraînement hors Git |

Les valeurs dérivées restent des données sur une personne : la projection du texte et les compteurs de profil ne permettent pas de relire le CV, mais un rapprochement avec un CV connu reste envisageable. Elles sont donc traitées comme des données pseudonymisées, non anonymes.

### Cadre juridique

**Loi organique tunisienne n° 2004-63** du 27 juillet 2004. Un déploiement réel demanderait au minimum : une finalité déclarée, le consentement de la personne, les formalités auprès de l'Instance nationale de protection des données personnelles (INPDP), le respect des droits d'accès, de rectification et d'opposition, une durée de conservation limitée et un encadrement de tout transfert à l'étranger.

**Comparaison avec le RGPD** (Union européenne) : base légale, minimisation et limitation de conservation, information des personnes, analyse d'impact pour les traitements à risque, et droit de ne pas faire l'objet d'une décision exclusivement automatisée (article 22). Le règlement européen sur l'IA classe en outre les systèmes de tri de candidatures parmi les systèmes à haut risque.

Ce projet ne remplit pas ces obligations et ne doit pas traiter de candidatures réelles.
