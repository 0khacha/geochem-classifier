# Ablation de l'argent : qu'apprend le classifieur sans Ag ?

*Résultats produits par `python -m experiments.ag_ablation.run_ablation` (graine 42, durée 2.4 min). Toutes les valeurs ci-dessous sont relues depuis `summary.csv` et `metadata.json`.*

## 1. Objectif et hypothèses

Le modèle de production atteint un macro-F1 d'environ 0,88 sur le jeu de test, et Ag figure parmi les variables les plus importantes. L'objectif est de mesurer ce que le modèle apprend sans Ag : (Q1) la perte de performance, en particulier pour POTENTIEL ; (Q2) les éléments qui prennent le relais ; (Q3) l'existence d'un signal discriminant indépendant de Ag.

Hypothèses formulées avant l'exécution de l'ablation (après examen des seules figures descriptives du modèle de production) :

- **H1** - Dépendance à Ag : retirer Ag fait perdre moins de 0,03 de macro-F1 (l'information de Ag est en partie redondante avec plusieurs traceurs corrélés à Ag), et le rappel POTENTIEL est la classe la plus touchée (baisse de rappel plus forte que pour STERILE et MINERAI).
- **H2** - Éléments relais : sans Ag, au moins 3 des 5 plus fortes hausses d'importance appartiennent au cortège connu de Ag (Pb, Zn, Sb, As, Bi, Cd, Cu, Hg, S).
- **H3** - Signal au-delà de Ag : la classification n'est pas un simple seuil de teneur en Ag. Les majeurs seuls (A4) atteignent un macro-F1 >= 0,50 (hasard ~0,33) et le modèle sans Ag (A1) est significativement meilleur que Ag seul (A5).

## 2. Données

- 2279 échantillons après nettoyage : STERILE 1844 (80.9%), POTENTIEL 179 (7.9%), MINERAI 256 (11.2%).
- 36 variables : 10 oxydes majeurs, 25 éléments traces, perte au feu (PF).
- Nettoyage (`src.preprocess.load_dataset`, identique à la production) : virgule décimale, `<x` -> x/2, `>x` -> x, valeur négative -> |x|/2 (sauf PF), valeur vide ou illisible -> manquante, libellés normalisés, doublons exacts retirés. Les valeurs manquantes sont imputées par la médiane à l'intérieur du pipeline, sur les plis d'entraînement uniquement.
- Variables les plus lacunaires (% de valeurs manquantes) : Nb 73 %, PF 31 %, S 25 %, W 16 %, Ge 9 %, Hg 4 %.
- 208 échantillons présentent des valeurs atypiques probablement liées à un lot ou un laboratoire (Ag exactement nul, As < 0,5 ppm ou Sb < 0,01 ppm), répartis ainsi : {'STERILE': 207, 'POTENTIEL': 1}. Voir l'analyse de sensibilité (§ 4.6).

## 3. Méthode

| ID | Variables | n |
|---|---|---|
| A0 | Toutes les variables | 36 |
| A1 | Sans Ag | 35 |
| A2 | Sans Ag ni As | 34 |
| A3 | Sans Ag ni son groupe (Pb, Cd, Zn, As, Sb) | 30 |
| A4 | Majeurs + PF | 11 |
| A5 | Ag seul | 1 |

- **Élément le plus corrélé à Ag** (A2) : As (ρ de Spearman = 0.45).
- **Groupe de Ag** (A3) : Ag, Pb, Cd, Zn, As, Sb. Règle : Ag reste seul avec une coupure à 0.50 (aucun |ρ| > 0.50 avec Ag) ; repli : premier groupe auquel Ag se rattache, hauteur 1-|ρ| = 0.591 (|ρ| moyen = 0.41).
- Les corrélations sont des ρ de Spearman calculés sur log1p ; le ρ de Spearman étant fondé sur les rangs, il est identique sur valeurs brutes.
- **Modèle** : `extratrees`, choisi comme en production (macro-F1 en validation croisée sur 80 % des données), hyperparamètres fixes (n_estimators=300, min_samples_leaf=2, max_depth=None, class_weight=balanced). Pipeline identique à la production : imputation médiane -> log1p -> standardisation -> modèle.
- **Validation** : validation croisée stratifiée répétée, 5 plis x 10 répétitions (50 plis), **mêmes plis pour toutes les conditions** (comparaison appariée).
- **Métriques par pli** : macro-F1, balanced accuracy, ROC-AUC un-contre-tous, rappel par classe.
- **Intervalles de confiance à 95 %** : t de Student avec la variance corrigée de Nadeau & Bengio (facteur 1/n + n_test/n_train), car les plis se recouvrent.
- **Tests appariés contre A0** : test t corrigé de Nadeau & Bengio (test principal) et test des rangs signés de Wilcoxon sur les 50 différences par pli (donné à titre indicatif : il suppose des plis indépendants et est donc trop optimiste). Taille d'effet : d_z de Cohen (différence moyenne / écart-type des différences).
- **Importance par permutation** (A0 et A1) : calculée sur chaque pli de test (3 permutations par variable), moyennée sur les 50 plis.
- **Ag comme cible** : HistGradientBoosting prédisant log1p(Ag) à partir des 35 autres variables, validation croisée 5 plis, R² hors-pli et importance par permutation sur les plis de test.
- **Dépendance partielle** : modèle A1 entraîné sur toutes les données (usage descriptif), valeurs brutes balayées de P1 à P99 sur échelle log.

## 4. Résultats

### 4.1 Performances par condition

Moyenne ± écart-type [IC 95 % corrigé] sur 50 plis.

| Condition | n var. | Macro-F1 | Balanced acc. | ROC-AUC | Rappel POTENTIEL |
|---|---|---|---|---|---|
| A0 Toutes les variables | 36 | 0.865 ± 0.025 [0.839 ; 0.891] | 0.848 ± 0.027 [0.819 ; 0.876] | 0.984 ± 0.005 [0.979 ; 0.989] | 0.638 ± 0.065 [0.570 ; 0.707] |
| A1 Sans Ag | 35 | 0.847 ± 0.028 [0.818 ; 0.875] | 0.835 ± 0.030 [0.803 ; 0.866] | 0.967 ± 0.011 [0.956 ; 0.979] | 0.650 ± 0.073 [0.574 ; 0.726] |
| A2 Sans Ag ni As | 34 | 0.839 ± 0.029 [0.809 ; 0.869] | 0.833 ± 0.031 [0.801 ; 0.865] | 0.956 ± 0.015 [0.940 ; 0.972] | 0.651 ± 0.072 [0.576 ; 0.725] |
| A3 Sans Ag ni son groupe (Pb, Cd, Zn, As, Sb) | 30 | 0.829 ± 0.025 [0.802 ; 0.855] | 0.821 ± 0.029 [0.790 ; 0.851] | 0.953 ± 0.016 [0.936 ; 0.970] | 0.634 ± 0.074 [0.557 ; 0.711] |
| A4 Majeurs + PF | 11 | 0.646 ± 0.027 [0.618 ; 0.673] | 0.611 ± 0.028 [0.582 ; 0.641] | 0.875 ± 0.016 [0.858 ; 0.891] | 0.354 ± 0.059 [0.292 ; 0.416] |
| A5 Ag seul | 1 | 0.597 ± 0.026 [0.570 ; 0.624] | 0.631 ± 0.034 [0.596 ; 0.666] | 0.816 ± 0.023 [0.791 ; 0.840] | 0.321 ± 0.071 [0.247 ; 0.395] |

Rappel par classe (moyenne ± écart-type) :

| Condition | STERILE | POTENTIEL | MINERAI |
|---|---|---|---|
| A0 | 0.987 ± 0.006 | 0.638 ± 0.065 | 0.918 ± 0.047 |
| A1 | 0.980 ± 0.008 | 0.650 ± 0.073 | 0.874 ± 0.053 |
| A2 | 0.975 ± 0.009 | 0.651 ± 0.072 | 0.873 ± 0.057 |
| A3 | 0.971 ± 0.010 | 0.634 ± 0.074 | 0.857 ± 0.051 |
| A4 | 0.954 ± 0.011 | 0.354 ± 0.059 | 0.526 ± 0.067 |
| A5 | 0.795 ± 0.031 | 0.321 ± 0.071 | 0.777 ± 0.063 |

Différence A0 - condition (positive = la condition est moins bonne que A0), [IC 95 % corrigé] :

| Condition | Macro-F1 | Rappel POTENTIEL |
|---|---|---|
| A1 | +0.018 [+0.003 ; +0.034], p = 0.024 (t corrigé), Wilcoxon p < 0,001, d_z = 1.21 | -0.012 [-0.049 ; +0.026], p = 0.528 (t corrigé), Wilcoxon p = 0.021, d_z = -0.33 |
| A2 | +0.026 [+0.007 ; +0.044], p = 0.007 (t corrigé), Wilcoxon p < 0,001, d_z = 1.46 | -0.012 [-0.048 ; +0.024], p = 0.493 (t corrigé), Wilcoxon p = 0.019, d_z = -0.36 |
| A3 | +0.036 [+0.015 ; +0.057], p = 0.001 (t corrigé), Wilcoxon p < 0,001, d_z = 1.77 | +0.004 [-0.044 ; +0.052], p = 0.857 (t corrigé), Wilcoxon p = 0.624, d_z = 0.09 |
| A4 | +0.219 [+0.184 ; +0.254], p < 0,001 (t corrigé), Wilcoxon p < 0,001, d_z = 6.56 | +0.284 [+0.215 ; +0.354], p < 0,001 (t corrigé), Wilcoxon p < 0,001, d_z = 4.25 |
| A5 | +0.268 [+0.235 ; +0.301], p < 0,001 (t corrigé), Wilcoxon p < 0,001, d_z = 8.52 | +0.317 [+0.206 ; +0.428], p < 0,001 (t corrigé), Wilcoxon p < 0,001, d_z = 2.99 |

Test complémentaire A1 contre A5 (macro-F1) : A1 - A5 = +0.250 [+0.213 ; +0.287], p < 0,001 (t corrigé).

![Comparaison des scores](comparaison_scores.png)

![Rappel par classe](rappel_par_classe.png)

![Matrices de confusion A0 / A1](confusion_A0_A1.png)

### 4.2 Corrélations et groupe de Ag

ρ de Spearman les plus élevés avec Ag : As 0.45, Pb 0.44, Cd 0.43, Sb 0.43, Hg 0.38, S 0.37, MnO 0.32, SiO2 -0.32.

![Dendrogramme](dendrogramme.png)

### 4.3 Déplacement de l'importance (A0 -> A1)

| Variable | Importance A0 | Importance A1 | Hausse |
|---|---|---|---|
| Hg | 0.0364 | 0.0500 | +0.0136 |
| Nb | 0.0027 | 0.0063 | +0.0036 |
| Pb | 0.0079 | 0.0114 | +0.0034 |
| Co | -0.0003 | 0.0031 | +0.0034 |
| Ni | 0.0007 | 0.0035 | +0.0027 |
| Sb | 0.0071 | 0.0093 | +0.0023 |
| W | 0.0007 | 0.0024 | +0.0018 |
| B | 0.0038 | 0.0047 | +0.0009 |
| Ag (A0) | 0.0507 | retiré | |

![Déplacement de l'importance](deplacement_importance.png)

### 4.4 Ag prédit par les autres éléments

R² hors-pli = 0.783 (par pli : 0.781 ± 0.037), RMSE = 0.772 en log1p. Variables les plus utiles pour prédire Ag : Hg (0.384), Sb (0.208), Pb (0.040), As (0.024), PF (0.012), Na2O (0.012).

![Régression de Ag](regression_Ag.png)

### 4.5 Éléments relais : dépendance partielle et distributions

| Élément | P(MINERAI) à P1 -> P99 | P(POTENTIEL) à P1 -> P99 | Seuil P(MINERAI) = 0,5 |
|---|---|---|---|
| Hg (ppm) | 0.11 -> 0.38 | 0.10 -> 0.12 | non atteint |
| Nb (g/t) | 0.16 -> 0.13 | 0.10 -> 0.12 | non atteint |
| Pb (g/t) | 0.10 -> 0.21 | 0.10 -> 0.13 | non atteint |
| Co (ppm) | 0.12 -> 0.13 | 0.10 -> 0.16 | non atteint |

![Dépendance partielle A1](dependance_partielle_A1.png)

![Distributions par classe](boxplots_elements_relais.png)

### 4.6 Sensibilité : sans les valeurs atypiques

Même protocole après retrait des 208 échantillons atypiques :

| Condition | Macro-F1 | Rappel POTENTIEL |
|---|---|---|
| A0 Toutes les variables | 0.867 ± 0.025 [0.840 ; 0.893] | 0.650 ± 0.067 [0.580 ; 0.720] |
| A1 Sans Ag | 0.846 ± 0.031 [0.813 ; 0.879] | 0.650 ± 0.074 [0.573 ; 0.727] |
| A5 Ag seul | 0.602 ± 0.025 [0.576 ; 0.627] | 0.327 ± 0.087 [0.236 ; 0.417] |

## 5. Discussion

**Q1 - Dépendance à Ag (H1 **partiellement confirmée**).** Retirer Ag fait passer le macro-F1 de 0.865 à 0.847 (perte 0.018 [0.003 ; 0.034], p = 0.024, t corrigé) : la perte est statistiquement significative mais inférieure au seuil de 0,03 fixé dans H1 (première partie confirmée). Le ROC-AUC passe de 0.984 à 0.967. Variation du rappel A1 - A0 : STERILE -0.007, POTENTIEL +0.012, MINERAI -0.044. Contrairement à la seconde partie de H1 (infirmée), le rappel POTENTIEL ne baisse pas (p = 0.528) ; la perte porte sur MINERAI (rappel 0.918 -> 0.874, p = 0.014) : sans Ag, une partie des échantillons minéralisés est classée POTENTIEL ou STERILE (matrices de confusion). Après retrait des échantillons atypiques, la perte A0 -> A1 vaut 0.021, du même ordre.

**Q2 - Éléments relais (H2 **infirmée**).** Les cinq plus fortes hausses d'importance sont Hg, Nb, Pb, Co, Ni, dont 2 appartiennent au cortège attendu de Ag (critère de H2 : au moins 3). Testée pli par pli avec le t corrigé (conservateur, importances bruitées sur ~450 échantillons de test), aucune hausse n'est significative : l'importance de Ag ne passe pas à un seul élément mais se répartit entre plusieurs variables corrélées. La plus forte hausse, Hg, représente 27% de l'importance que portait Ag (0.051). Détail :

- **Hg** (hausse +0.0136 [-0.0045 ; +0.0318], p = 0.137) : traceur de halo distal / épithermal, présent dans les fahlores argentifères.
- **Nb** (hausse +0.0036 [-0.0071 ; +0.0144], p = 0.503) : pas d’association connue avec Ag.
- **Pb** (hausse +0.0034 [-0.0071 ; +0.0140], p = 0.517) : galène, souvent argentifère : association Ag-Pb-Zn classique.
- **Co** (hausse +0.0034 [-0.0056 ; +0.0124], p = 0.454) : lithologie mafique ou sulfures.
- **Ni** (hausse +0.0027 [-0.0052 ; +0.0106], p = 0.490) : lithologie mafique.

*Attention* : Nb est manquant pour une grande partie des échantillons (STERILE 80 %, POTENTIEL 25 %, MINERAI 52 %). Ce taux diffère fortement entre classes (55 points d'écart) : le modèle peut exploiter le fait que l'élément ait été analysé ou non (lot, campagne) plutôt que sa teneur ; son rôle de relais n'est pas interprétable géochimiquement.

La régression montre que les autres variables expliquent une part importante de la variance de log(Ag) (R² = 0.78), surtout Hg et Sb ; Hg est aussi la plus forte hausse d'importance dans le classifieur sans Ag. Un couplage Ag-Hg-Sb est cohérent avec un argent porté en partie par des sulfosels (fahlores argentifères). Ag est donc en grande partie redondant, ce qui explique la faible perte en A1.

**Q3 - Signal au-delà de Ag (H3 **confirmée**).** Les majeurs seuls (A4) atteignent un macro-F1 de 0.646, nettement au-dessus du hasard (~0,33) : la composition en majeurs (halo d'altération, lithologie) porte une information propre. Ag seul (A5) atteint 0.597 ; A1 fait mieux que A5 de 0.250 (p < 0,001). Retirer en plus tout le groupe de Ag (A3, 30 variables restantes) donne encore 0.829 ; Hg, qui n'appartient pas au groupe de Ag dans le dendrogramme, reste disponible dans cette condition. Le rappel POTENTIEL l'illustre le mieux : 0.32 avec Ag seul, mais 0.65 sans Ag et 0.63 sans le groupe de Ag, autant qu'avec toutes les variables (0.64) : la classe POTENTIEL est reconnue par d'autres variables que Ag. Ag seul reconnaît en revanche bien MINERAI (rappel 0.78). La classification n'est donc pas un simple seuil de teneur en Ag déguisé.

**Limites.**

- *Pas de validation groupée par sondage* : le fichier ne contient pas d'identifiant de sondage ou de zone. Des échantillons voisins, très corrélés, se retrouvent des deux côtés des plis ; les scores absolus sont probablement optimistes. Les comparaisons entre conditions, appariées sur les mêmes plis, sont moins affectées que les niveaux absolus.
- *Circularité possible* : si les libellés MINERAI / POTENTIEL ont été attribués à partir de teneurs (notamment en Ag ou en métaux de base), le modèle réapprend en partie la règle d'étiquetage ; la performance de A5 et la place de Ag dans A0 en seraient gonflées.
- *Artefacts de lot* : 208 échantillons à valeurs atypiques sont presque tous STERILE. Un modèle peut s'en servir comme raccourci ; l'analyse de sensibilité en mesure l'effet.
- *Importance par permutation* : avec des variables corrélées, l'importance d'un groupe se répartit entre ses membres et chaque membre paraît moins important qu'il ne l'est.
- *Choix des conditions* : les corrélations qui définissent A2 et A3 sont calculées sur tout le jeu (information non supervisée, sans la cible) ; hyperparamètres fixes, non réoptimisés par condition.

## 6. Conclusion et suites

Sans Ag, le modèle conserve l'essentiel de sa capacité de discrimination (macro-F1 0.847 contre 0.865) ; le relais est pris de façon diffuse par plusieurs variables corrélées (Hg, Nb, Pb en tête, hausses non significatives), et la classe POTENTIEL ne dépend pas de Ag. Ag sert surtout à reconnaître MINERAI. Suites proposées :
1. Validation groupée par sondage ou par zone dès qu'un identifiant est disponible (`--group-col`).
2. Clarifier la règle d'attribution des libellés pour évaluer la circularité.
3. Vérifier auprès du laboratoire l'origine des valeurs nulles de Ag et des valeurs très basses de As et Sb.
4. Ablation par groupe de variables (majeurs, cortège Pb-Zn, cortège Bi-Se-Sn) et rapports d'éléments.
5. Réoptimiser les hyperparamètres par condition (validation croisée imbriquée).
6. Tester l'effet des valeurs manquantes informatives (Nb) : indicateurs de valeur manquante explicites, ou retrait de Nb (`--drop-cols`).
