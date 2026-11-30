# Correction de Holm-Bonferroni des tests appariés

Correction de Holm-Bonferroni sur l'ensemble des comparaisons du tableau (famille), au seuil de 5 % : `p_holm` est la p-valeur ajustée, `significant_holm` le verdict corrigé. Une p-valeur bootstrap nulle est remplacée par 1 / (n_boot + 1) avant correction. `significant_5pct` reste le verdict de l'IC 95 % non corrigé. Généré par `python -m experiments.run_holm_correction`.

| famille                                       |   tests |   significatifs_ic95 |   significatifs_holm |   verdicts_modifies |
|:----------------------------------------------|--------:|---------------------:|---------------------:|--------------------:|
| Benchmark par défaut (une graine)             |      22 |                   18 |                   17 |                   1 |
| Modèles réglés et ensembles, fenêtre 10 jours |      14 |                    8 |                    7 |                   1 |
| Modèles réglés et ensembles, fenêtre 20 jours |       7 |                    4 |                    4 |                   0 |

## Benchmark par défaut (une graine) (`paired_tests`)

| hypothesis                           | a                            | b                       |   delta_auc_pr |   ci_low |   ci_high |   p_value |   p_holm | significant_5pct   | significant_holm   |
|:-------------------------------------|:-----------------------------|:------------------------|---------------:|---------:|----------:|----------:|---------:|:-------------------|:-------------------|
| HS2 : ML classique vs séquentiel  | xgboost (base)               | lstm (base)             |         0.5738 |   0.4523 |    0.6601 |     0     |    0.011 | True               | True               |
| HS2 : ML classique vs séquentiel  | xgboost (base)               | gru (base)              |         0.5701 |   0.4521 |    0.6544 |     0     |    0.011 | True               | True               |
| HS2 : ML classique vs séquentiel  | xgboost (ueba_full)          | lstm (ueba_full)        |         0.1233 |   0.0736 |    0.1933 |     0     |    0.011 | True               | True               |
| HS2 : ML classique vs séquentiel  | xgboost (ueba_full)          | gru (ueba_full)         |         0.1658 |   0.0862 |    0.273  |     0     |    0.011 | True               | True               |
| Ensembles vs autres classiques | xgboost (base)               | random_forest (base)    |         0.2795 |   0.1671 |    0.4601 |     0     |    0.011 | True               | True               |
| Ensembles vs autres classiques | random_forest (base)         | svm (base)              |         0.4999 |   0.2766 |    0.6188 |     0     |    0.011 | True               | True               |
| HS1 : apport des indicateurs UEBA      | xgboost (ueba_profile)       | xgboost (base)          |         0.1365 |   0.0767 |    0.2491 |     0     |    0.011 | True               | True               |
| HS1 : apport des indicateurs UEBA      | xgboost (ueba_peers)         | xgboost (ueba_profile)  |         0.0035 |  -0.0021 |    0.014  |     0.226 |    0.678 | False              | False              |
| HS1 : apport des indicateurs UEBA      | xgboost (ueba_full)          | xgboost (ueba_peers)    |        -0.0066 |  -0.0218 |    0.0002 |     0.081 |    0.324 | False              | False              |
| HS1 : apport des indicateurs UEBA      | xgboost (ueba_full)          | xgboost (base)          |         0.1334 |   0.0736 |    0.2423 |     0     |    0.011 | True               | True               |
| HS1 : apport des indicateurs UEBA      | lstm (ueba_full)             | lstm (base)             |         0.5839 |   0.4753 |    0.6867 |     0     |    0.011 | True               | True               |
| HS1 : apport des indicateurs UEBA      | isolation_forest (ueba_full) | isolation_forest (base) |         0.0031 |   0.0016 |    0.0058 |     0     |    0.011 | True               | True               |
| HS1 : apport des indicateurs UEBA      | autoencoder (ueba_full)      | autoencoder (base)      |         0.0613 |   0.0227 |    0.1518 |     0     |    0.011 | True               | True               |
| Robustesse : sans volume web         | xgboost (ueba_robust)        | xgboost (base_robust)   |         0.4605 |   0.3518 |    0.5862 |     0     |    0.011 | True               | True               |
| Robustesse : sans volume web         | lstm (ueba_robust)           | lstm (base_robust)      |         0.3546 |   0.2427 |    0.4675 |     0.001 |    0.011 | True               | True               |
| Robustesse : sans volume web         | gru (ueba_robust)            | gru (base_robust)       |         0.3516 |   0.1784 |    0.5319 |     0     |    0.011 | True               | True               |
| Robustesse : sans volume web         | xgboost (base_robust)        | gru (base_robust)       |         0.0497 |  -0.0999 |    0.2052 |     0.657 |    1     | False              | False              |
| Robustesse : sans volume web         | xgboost (base_robust)        | lstm (base_robust)      |         0.0046 |  -0.1297 |    0.1409 |     0.986 |    1     | False              | False              |
| Robustesse : sans volume web         | xgboost (base)               | xgboost (base_robust)   |         0.5503 |   0.4153 |    0.6586 |     0     |    0.011 | True               | True               |
| Robustesse : sans volume web         | xgboost (ueba_robust)        | gru (ueba_robust)       |         0.1586 |   0.0627 |    0.2285 |     0.002 |    0.012 | True               | True               |
| Robustesse : sans volume web         | xgboost (ueba_robust)        | lstm (ueba_robust)      |         0.1106 |   0.0101 |    0.2182 |     0.032 |    0.16  | True               | False              |
| Robustesse : sans volume web         | xgboost (ueba_full)          | xgboost (ueba_robust)   |         0.2232 |   0.1018 |    0.3862 |     0     |    0.011 | True               | True               |

**Verdicts qui changent après correction :**

| hypothesis                   | a                     | b                  |   delta_auc_pr |   ci_low |   ci_high |   p_value |   p_holm | significant_5pct   | significant_holm   |
|:-----------------------------|:----------------------|:-------------------|---------------:|---------:|----------:|----------:|---------:|:-------------------|:-------------------|
| Robustesse : sans volume web | xgboost (ueba_robust) | lstm (ueba_robust) |         0.1106 |   0.0101 |    0.2182 |     0.032 |     0.16 | True               | False              |

## Modèles réglés et ensembles, fenêtre 10 jours (`tuned_paired_ensemble_tests`)

| feature_set   | a                | b              |   delta_auc_pr |   ci_low |   ci_high |   p_value |   p_holm | significant_5pct   | significant_holm   |
|:--------------|:-----------------|:---------------|---------------:|---------:|----------:|----------:|---------:|:-------------------|:-------------------|
| base_robust   | xgboost          | gru            |        -0.0108 |  -0.1577 |    0.1242 |     0.793 |    1     | False              | False              |
| base_robust   | xgboost          | lstm           |        -0.0993 |  -0.224  |    0.0142 |     0.1   |    0.546 | False              | False              |
| base_robust   | xgboost + gru    | xgboost        |         0.2079 |   0.1258 |    0.3211 |     0     |    0.007 | True               | True               |
| base_robust   | xgboost + gru    | gru            |         0.1971 |   0.0878 |    0.3177 |     0     |    0.007 | True               | True               |
| base_robust   | xgboost + lstm   | xgboost        |         0.251  |   0.1783 |    0.334  |     0     |    0.007 | True               | True               |
| base_robust   | ensemble pondéré | xgboost        |         0.1838 |   0.1248 |    0.2521 |     0     |    0.007 | True               | True               |
| base_robust   | ensemble pondéré | xgboost + lstm |        -0.0672 |  -0.1137 |   -0.0312 |     0     |    0.007 | True               | True               |
| ueba_robust   | xgboost          | gru            |         0.1512 |   0.0592 |    0.2611 |     0     |    0.007 | True               | True               |
| ueba_robust   | xgboost          | lstm           |         0.1139 |   0.0055 |    0.2233 |     0.036 |    0.252 | True               | False              |
| ueba_robust   | xgboost + gru    | xgboost        |         0.0281 |  -0.0042 |    0.0792 |     0.091 |    0.546 | False              | False              |
| ueba_robust   | xgboost + gru    | gru            |         0.1793 |   0.1053 |    0.2862 |     0     |    0.007 | True               | True               |
| ueba_robust   | xgboost + lstm   | xgboost        |         0.0191 |  -0.0309 |    0.0841 |     0.354 |    1     | False              | False              |
| ueba_robust   | ensemble pondéré | xgboost        |         0      |   0      |    0      |     1     |    1     | False              | False              |
| ueba_robust   | ensemble pondéré | xgboost + lstm |        -0.0191 |  -0.0841 |    0.0309 |     0.354 |    1     | False              | False              |

**Verdicts qui changent après correction :**

| feature_set   | a       | b    |   delta_auc_pr |   ci_low |   ci_high |   p_value |   p_holm | significant_5pct   | significant_holm   |
|:--------------|:--------|:-----|---------------:|---------:|----------:|----------:|---------:|:-------------------|:-------------------|
| ueba_robust   | xgboost | lstm |         0.1139 |   0.0055 |    0.2233 |     0.036 |    0.252 | True               | False              |

## Modèles réglés et ensembles, fenêtre 20 jours (`tuned_paired_ensemble_tests_w20`)

| feature_set   | a                | b              |   delta_auc_pr |   ci_low |   ci_high |   p_value |   p_holm | significant_5pct   | significant_holm   |
|:--------------|:-----------------|:---------------|---------------:|---------:|----------:|----------:|---------:|:-------------------|:-------------------|
| ueba_robust   | xgboost          | gru            |         0.1577 |   0.0483 |    0.2628 |     0.001 |   0.005  | True               | True               |
| ueba_robust   | xgboost          | lstm           |         0.0507 |  -0.0541 |    0.1294 |     0.316 |   0.735  | False              | False              |
| ueba_robust   | xgboost + gru    | xgboost        |         0.0224 |  -0.0163 |    0.086  |     0.245 |   0.735  | False              | False              |
| ueba_robust   | xgboost + gru    | gru            |         0.1801 |   0.1025 |    0.2767 |     0     |   0.0035 | True               | True               |
| ueba_robust   | xgboost + lstm   | xgboost        |         0.0535 |   0.0203 |    0.1179 |     0.001 |   0.005  | True               | True               |
| ueba_robust   | ensemble pondéré | xgboost        |         0.0488 |   0.0275 |    0.0868 |     0     |   0.0035 | True               | True               |
| ueba_robust   | ensemble pondéré | xgboost + lstm |        -0.0047 |  -0.0428 |    0.0163 |     0.649 |   0.735  | False              | False              |
