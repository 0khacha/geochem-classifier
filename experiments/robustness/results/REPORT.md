# Contrôles de robustesse du modèle de production

*Résultats produits par `python -m experiments.robustness.run_robustness` (graine 42, durée 1.6 min). Valeurs relues depuis `summary.csv`, `tests.csv` et `metadata.json`.*

## 1. Objectif et hypothèses

L'expérience d'ablation de Ag a mis en évidence deux sources possibles de raccourcis : (i) Nb, manquant pour une grande partie des échantillons avec un taux très différent selon la classe ; (ii) une signature de lot (Ag exactement nul, As et Sb très bas, limites de détection différentes selon les campagnes). L'objectif est de mesurer la dépendance du modèle à ces artefacts et de décider des colonnes à conserver en production.

Hypothèses formulées avant l'exécution :

- **H1** - Artefact Nb : l'information de Nb tient surtout à son taux de valeurs manquantes, très différent entre classes. Retirer Nb (N-a) coûte moins de 0,01 de macro-F1, et ajouter des indicateurs de valeur manquante (N-c) ne change pas le score de plus de 0,01 (dans un sens ou dans l'autre).
- **H2** - Signature de lot : le modèle ne dépend pas des valeurs atypiques de lot. Exclure les échantillons atypiques (L-a) et harmoniser les limites de détection (L-b) coûtent chacun moins de 0,01 de macro-F1.

Règle de décision fixée avant l'exécution : si N-a ou N-b perd moins de 0,01 de macro-F1 par rapport à A0 (moyenne des différences appariées), les colonnes correspondantes sont retirées du modèle de production ; si les deux conditions satisfont la règle, l'ensemble le plus large (N-b) est retenu.

## 2. Données

- 2279 échantillons après nettoyage : STERILE 1844 (80.9%), POTENTIEL 179 (7.9%), MINERAI 256 (11.2%) ; 36 variables ; nettoyage identique à la production (`load_dataset`).
- Valeurs manquantes par classe (variables à plus de 5 % de manquants) :

| Variable | Total | STERILE | POTENTIEL | MINERAI |
|---|---|---|---|---|
| Ge (g/t) | 9.1 % | 10.7 % | 5.0 % | 0.0 % |
| Nb (g/t) | 72.5 % | 80.0 % | 24.6 % | 52.3 % |
| S (%) | 25.1 % | 29.7 % | 12.8 % | 0.4 % |
| W (g/t) | 16.4 % | 19.4 % | 8.4 % | 0.4 % |
| PF (%) | 31.2 % | 37.0 % | 14.5 % | 0.4 % |

- Échantillons atypiques (Ag = 0, As < 0,5 ppm ou Sb < 0,01 ppm) : 208 : 207 STERILE, 1 POTENTIEL.
- Limites de détection explicites (`<x`) : 20 éléments en ont ; 8 ont des limites différentes selon les échantillons (indice de plusieurs campagnes ou méthodes) : B (5 à 20), Be (0.1 à 0.2), Bi (0.1 à 20), Li (0.1 à 15), Se (0.1 à 40), Sn (0.1 à 20), W (22 à 23), Y (2 à 23). Ag, As et Sb n'ont aucune limite explicite : leurs valeurs atypiques sont des zéros ou des valeurs très basses, traités par L-a et non par L-b.

## 3. Méthode

| ID | Condition |
|---|---|
| A0 | Toutes les variables (référence) |
| N-a | Sans Nb |
| N-b | Sans Nb, PF (> 30 % manquants) |
| N-c | Toutes + indicateurs de valeur manquante |
| L-a-eval | Modèle A0 évalué sans les atypiques |
| L-a | Entraîné et évalué sans les atypiques |
| L-b | Limites de détection harmonisées |

- **Modèle** : `extratrees`, choisi comme en production, hyperparamètres fixes ; pipeline de production (imputation médiane -> log1p -> standardisation -> modèle). N-c ajoute à l'imputation un indicateur binaire par colonne ayant des valeurs manquantes (`SimpleImputer(add_indicator=True)`).
- **Validation** : 5 plis x 10 répétitions stratifiés, mêmes plis pour toutes les conditions (protocole de l'expérience d'ablation de Ag).
- **L-a** : dans chaque pli, les échantillons atypiques sont retirés de l'entraînement et du test. Le jeu de test changeant, deux comparaisons sont faites : L-a contre A0 (effet total) et L-a contre L-a-eval, le modèle A0 évalué sur les mêmes échantillons de test que L-a (effet de l'entraînement seul).
- **L-b** : pour chaque élément ayant des limites explicites, toute valeur inférieure à la limite la plus haute observée est remplacée par cette limite / 2 (règle `<x` -> x/2 appliquée à une limite commune). Les limites sont lues sur tout le fichier (information sans la cible).
- **Statistiques** : IC à 95 % et test t apparié corrigés de Nadeau & Bengio ; Wilcoxon et d_z dans `tests.csv`.

## 4. Résultats

### 4.1 Scores par condition

Moyenne ± écart-type [IC 95 % corrigé] sur 50 plis.

| Condition | Macro-F1 | Balanced acc. | ROC-AUC | Rappel POTENTIEL | Rappel MINERAI |
|---|---|---|---|---|---|
| A0 Toutes les variables (référence) | 0.865 ± 0.025 [0.839 ; 0.891] | 0.848 ± 0.027 [0.819 ; 0.876] | 0.984 ± 0.005 [0.979 ; 0.989] | 0.638 ± 0.065 [0.570 ; 0.707] | 0.918 ± 0.047 [0.869 ; 0.966] |
| N-a Sans Nb | 0.859 ± 0.027 [0.830 ; 0.887] | 0.843 ± 0.029 [0.812 ; 0.874] | 0.983 ± 0.006 [0.977 ; 0.989] | 0.637 ± 0.072 [0.562 ; 0.713] | 0.906 ± 0.050 [0.853 ; 0.958] |
| N-b Sans Nb, PF (> 30 % manquants) | 0.863 ± 0.026 [0.836 ; 0.891] | 0.847 ± 0.029 [0.816 ; 0.877] | 0.983 ± 0.006 [0.977 ; 0.989] | 0.644 ± 0.071 [0.570 ; 0.717] | 0.911 ± 0.049 [0.859 ; 0.962] |
| N-c Toutes + indicateurs de valeur manquante | 0.872 ± 0.023 [0.848 ; 0.895] | 0.861 ± 0.025 [0.835 ; 0.886] | 0.982 ± 0.006 [0.976 ; 0.989] | 0.664 ± 0.065 [0.596 ; 0.732] | 0.934 ± 0.040 [0.892 ; 0.976] |
| L-a-eval Modèle A0 évalué sans les atypiques | 0.865 ± 0.025 [0.840 ; 0.890] | 0.848 ± 0.028 [0.821 ; 0.876] | 0.983 ± 0.005 [0.977 ; 0.988] | 0.642 ± 0.065 [0.577 ; 0.706] | 0.918 ± 0.047 [0.871 ; 0.964] |
| L-a Entraîné et évalué sans les atypiques | 0.867 ± 0.025 [0.841 ; 0.894] | 0.852 ± 0.027 [0.823 ; 0.880] | 0.983 ± 0.005 [0.977 ; 0.989] | 0.646 ± 0.068 [0.576 ; 0.717] | 0.923 ± 0.045 [0.876 ; 0.970] |
| L-b Limites de détection harmonisées | 0.860 ± 0.026 [0.832 ; 0.887] | 0.842 ± 0.029 [0.811 ; 0.872] | 0.985 ± 0.005 [0.979 ; 0.990] | 0.619 ± 0.072 [0.544 ; 0.695] | 0.918 ± 0.043 [0.872 ; 0.963] |

### 4.2 Écarts appariés (condition - référence), macro-F1

| Condition | Référence | Écart [IC 95 %], p, d_z |
|---|---|---|
| N-a | A0 | -0.006 [-0.017 ; +0.005], p = 0.262, d_z = -0.59 |
| N-b | A0 | -0.002 [-0.013 ; +0.009], p = 0.762, d_z = -0.16 |
| N-c | A0 | +0.007 [-0.005 ; +0.018], p = 0.234, d_z = 0.63 |
| L-a-eval | A0 | -0.000 [-0.002 ; +0.002], p = 0.969, d_z = -0.02 |
| L-a | A0 | +0.002 [-0.006 ; +0.011], p = 0.570, d_z = 0.30 |
| L-a | L-a-eval | +0.002 [-0.006 ; +0.011], p = 0.565, d_z = 0.29 |
| L-b | A0 | -0.005 [-0.017 ; +0.007], p = 0.395, d_z = -0.45 |

![Synthèse des écarts](synthese_ecarts.png)

![Artefact Nb](comparaison_nb.png)

![Valeurs manquantes par classe](valeurs_manquantes_par_classe.png)

![Signature de lot](comparaison_lots.png)

![Limites de détection](limites_detection.png)

![Rappel par classe](rappel_par_classe.png)

## 5. Discussion

**Artefact Nb (H1 **confirmée**).** Écart de macro-F1 sans Nb : -0.006 [-0.017 ; +0.005], p = 0.262, d_z = -0.59 ; sans les colonnes à plus de 30 % de manquants (Nb, PF) : -0.002 [-0.013 ; +0.009], p = 0.762, d_z = -0.16. Avec les indicateurs de valeur manquante : +0.007 [-0.005 ; +0.018], p = 0.234, d_z = 0.63. Retirer Nb ne coûte presque rien : son importance apparente reflétait surtout son motif de valeurs manquantes. Le gain apporté par les indicateurs n'est pas significatif (p = 0.234), mais le motif de valeurs manquantes n'est pas limité à Nb : Ge (STERILE 11 %, MINERAI 0 %), S (STERILE 30 %, MINERAI 0 %), W (STERILE 19 %, MINERAI 0 %), PF (STERILE 37 %, MINERAI 0 %). Les échantillons MINERAI sont presque toujours analysés complètement, les STERILE beaucoup moins : c'est une signature du plan d'échantillonnage, que le modèle peut exploiter à travers les colonnes conservées (la médiane imputée reste reconnaissable). Rappel POTENTIEL sans Nb : -0.001 [-0.026 ; +0.024], p = 0.931, d_z = -0.05 ; rappel MINERAI : -0.012 [-0.038 ; +0.015], p = 0.377, d_z = -0.46.

**Décision.** La condition N-b satisfait la règle (perte < 0,01) : Nb (g/t), PF (%) sont retirés du modèle de production (`EXCLUDED_FEATURES` dans `src/config.py`). Les colonnes restent acceptées en entrée mais ne sont plus utilisées. Score du modèle de production retenu (N-b) en validation croisée répétée : macro-F1 0.863 ± 0.026 [0.836 ; 0.891].

**Signature de lot (H2 **confirmée**).** Écart de macro-F1 en excluant les 208 échantillons atypiques : +0.002 [-0.006 ; +0.011], p = 0.570, d_z = 0.30 ; sur les mêmes échantillons de test, le modèle entraîné sans eux diffère du modèle A0 de +0.002 [-0.006 ; +0.011], p = 0.565, d_z = 0.29. Cet écart est négligeable : le modèle n'utilise pas ces valeurs comme raccourci ; ces échantillons sont presque tous STERILE et restent faciles à classer avec les autres variables. Écart avec les limites de détection harmonisées (L-b) : -0.005 [-0.017 ; +0.007], p = 0.395, d_z = -0.45. Ce traitement est sévère : Y (2117 valeurs), Se (2105 valeurs), Sn (1820 valeurs), Bi (1710 valeurs), W (1419 valeurs) sont ramenés à une constante pour plus de la moitié des échantillons, la limite la plus haute dépassant la plupart des mesures. Même ainsi, la différence de limites entre campagnes n'est pas un raccourci important.

**Limites.**

- Pas de validation groupée par sondage (aucun identifiant dans le fichier) : niveaux absolus probablement optimistes ; les comparaisons appariées le sont moins.
- L-b ne traite que les éléments ayant des limites explicites ; Ag, As et Sb n'en ont pas.
- Les échantillons atypiques sont définis par trois règles simples ; d'autres effets de lot (unités, méthodes d'attaque) peuvent exister sans être visibles ainsi.
- PF (perte au feu) est une mesure physique utile (volatils, carbonates, sulfures) ; elle est retirée par application de la règle des 30 %, non parce qu'elle serait un artefact. Sa perte coûte peu ici, mais elle pourra être réintroduite si elle est mesurée systématiquement.
- Les colonnes conservées S, W et Ge ont elles aussi des valeurs manquantes plus fréquentes chez les STERILE : l'artefact de valeurs manquantes est réduit, pas éliminé.
- Hyperparamètres fixes, non réoptimisés par condition ; règle de décision fondée sur la moyenne des écarts, les IC sont donnés pour juger de l'incertitude.

## 6. Conclusion et suites

Modèle de production retenu : condition N-b, sans Nb, PF, macro-F1 en validation croisée répétée 0.863 ± 0.026 [0.836 ; 0.891]. Suites :
1. Obtenir un identifiant de sondage ou de campagne pour une validation groupée et pour tester directement l'effet de lot.
2. Demander au laboratoire les limites de détection de Ag, As et Sb et l'origine des valeurs nulles.
3. Réévaluer Nb et PF si une campagne complète est analysée pour ces éléments.
4. Tester une imputation qui ne révèle pas l'absence de mesure (imputation multiple ou par régression sur les autres éléments) pour S, W et Ge.
