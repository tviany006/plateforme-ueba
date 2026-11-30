# Démarrage sans incident connu : choix de la règle sur la validation

Généré par `python -m experiments.run_demarrage_froid`. File de 5 journées par jour, réentraînement tous les 7 jours. Isolation Forest au départ, puis XGBoost (graine 42).

**Règle de choix (validation)** : le plus d'initiés détectés, puis la meilleure AUC-PR sur les initiés non encore confirmés, puis la meilleure AUC-PR.

**Règle retenue** : historique présumé normal, 5.

| partition   | regle                                        | bascule_vers_xgboost   |   auc_pr |   auc_pr_non_confirmes |   precision_journee |   rappel_journees |   inities_detectes |   inities |   delai_median_jours |   enquetes_par_jour |   precision_enquete |
|:------------|:---------------------------------------------|:-----------------------|---------:|-----------------------:|--------------------:|------------------:|-------------------:|----------:|---------------------:|--------------------:|--------------------:|
| validation  | étiquettes seules, 1                         | True                   |   0.0672 |                 0.0271 |              0.0787 |            0.129  |                 12 |        16 |                    0 |              3.6393 |              0.0721 |
| validation  | étiquettes seules, 3                         | True                   |   0.0672 |                 0.0271 |              0.0787 |            0.129  |                 12 |        16 |                    0 |              3.6393 |              0.0721 |
| validation  | étiquettes seules, 5                         | True                   |   0.0977 |                 0.0308 |              0.1016 |            0.1667 |                 12 |        16 |                    0 |              3.1148 |              0.0842 |
| validation  | historique présumé normal, 1                 | True                   |   0.0491 |                 0.0192 |              0.0754 |            0.1237 |                 11 |        16 |                    0 |              3.1311 |              0.0838 |
| validation  | historique présumé normal, 3                 | True                   |   0.0491 |                 0.0192 |              0.0754 |            0.1237 |                 11 |        16 |                    0 |              3.1311 |              0.0838 |
| validation  | historique présumé normal, 5                 | True                   |   0.122  |                 0.0366 |              0.1082 |            0.1774 |                 13 |        16 |                    0 |              2.7377 |              0.1018 |
| test        | règle retenue : historique présumé normal, 5 | True                   |   0.01   |                 0.0092 |              0.0117 |            0.0335 |                  8 |        16 |                    0 |              2.9124 |              0.0351 |
| test        | Isolation Forest seule (figée)               | False                  |   0.0112 |                 0.01   |              0.0117 |            0.0335 |                  8 |        16 |                    0 |              2.1606 |              0.0372 |

## Test apparié (bootstrap sur les utilisateurs, 1 000 tirages)

| comparaison                            | portee                       |   ecart_auc_pr |   ic_bas |   ic_haut |     p |
|:---------------------------------------|:-----------------------------|---------------:|---------:|----------:|------:|
| règle retenue − Isolation Forest seule | toutes les journées          |        -0.0012 |  -0.0037 |    0.002  | 0.322 |
| règle retenue − Isolation Forest seule | initiés non encore confirmés |        -0.0011 |  -0.0033 |    0.0031 | 0.412 |
