# Contrôles de robustesse du modèle final (jeu `ueba_robust`)

Généré par `python -m experiments.run_robustness_checks`. Aucun choix n'est fait d'après le test. Le modèle final retenu par la validation est XGBoost seul (5 graines).

## 1. Rangs au sein du test ou par rapport à la validation

Même règle de seuil (TFP 1% sur la validation). Avec des rangs calculés par rapport à la validation, le TFP du test n'est plus garanti par construction et mesure la dérive réelle.

| rangs                                    |   auc_pr |   tfp_test |   rappel |   precision |   alertes_par_jour |
|:-----------------------------------------|---------:|-----------:|---------:|------------:|-------------------:|
| au sein du test (protocole publié)       |   0.7931 |     0.0113 |   0.9540 |      0.1937 |             8.5912 |
| par rapport à la validation (déployable) |   0.7941 |     0.0100 |   0.9456 |      0.2126 |             7.7591 |

## 2. Ablation des variables de contenu liées aux scénarios

XGBoost, configuration Optuna, 5 graines (scores bruts moyennés). Test apparié par bootstrap sur les utilisateurs (sans − avec).

| variables                                                                        |   auc_pr_validation |   auc_pr_test |   delta_test | ic95            |   p_value |
|:---------------------------------------------------------------------------------|--------------------:|--------------:|-------------:|:----------------|----------:|
| ueba_robust complet (63)                                                         |              0.7737 |        0.7924 |     nan      | nan             |  nan      |
| sans n_http_job_search, n_http_leak, n_http_job_search_z30, n_http_leak_z30 (59) |              0.6827 |        0.7111 |      -0.0812 | -0.109 ; -0.053 |    0.0010 |

## 3. AUC-PR hors scénario 2

| positifs           |   journees_positives |   inities |   prevalence |   auc_pr_modele_final |
|:-------------------|---------------------:|----------:|-------------:|----------------------:|
| tous les scénarios |                  239 |        16 |       0.0028 |                0.7931 |
| hors scénario 2    |                   18 |         8 |       0.0002 |                0.7728 |

## 4. Correction de Holm sur une seule famille

36 comparaisons. Significatives : 24 avec une famille par fichier, 24 avec une seule famille. Comparaisons qui perdent leur significativité : 0.

| source                      | hypothesis                           | feature_set   | a                            | b                       |   delta_auc_pr |   p_value |   p_holm_par_fichier |   p_holm_global | significatif_par_fichier   | significatif_global   |
|:----------------------------|:-------------------------------------|:--------------|:-----------------------------|:------------------------|---------------:|----------:|---------------------:|----------------:|:---------------------------|:----------------------|
| paired_tests                | HS2 : ML classique vs séquentiel  | nan           | xgboost (base)               | lstm (base)             |         0.5738 |    0.0000 |               0.0110 |          0.0180 | True                       | True                  |
| paired_tests                | HS2 : ML classique vs séquentiel  | nan           | xgboost (base)               | gru (base)              |         0.5701 |    0.0000 |               0.0110 |          0.0180 | True                       | True                  |
| paired_tests                | HS2 : ML classique vs séquentiel  | nan           | xgboost (ueba_full)          | lstm (ueba_full)        |         0.1233 |    0.0000 |               0.0110 |          0.0180 | True                       | True                  |
| paired_tests                | HS2 : ML classique vs séquentiel  | nan           | xgboost (ueba_full)          | gru (ueba_full)         |         0.1658 |    0.0000 |               0.0110 |          0.0180 | True                       | True                  |
| paired_tests                | Ensembles vs autres classiques | nan           | xgboost (base)               | random_forest (base)    |         0.2795 |    0.0000 |               0.0110 |          0.0180 | True                       | True                  |
| paired_tests                | Ensembles vs autres classiques | nan           | random_forest (base)         | svm (base)              |         0.4999 |    0.0000 |               0.0110 |          0.0180 | True                       | True                  |
| paired_tests                | HS1 : apport des indicateurs UEBA      | nan           | xgboost (ueba_profile)       | xgboost (base)          |         0.1365 |    0.0000 |               0.0110 |          0.0180 | True                       | True                  |
| paired_tests                | HS1 : apport des indicateurs UEBA      | nan           | xgboost (ueba_peers)         | xgboost (ueba_profile)  |         0.0035 |    0.2260 |               0.6780 |          1.0000 | False                      | False                 |
| paired_tests                | HS1 : apport des indicateurs UEBA      | nan           | xgboost (ueba_full)          | xgboost (ueba_peers)    |        -0.0066 |    0.0810 |               0.3240 |          0.8100 | False                      | False                 |
| paired_tests                | HS1 : apport des indicateurs UEBA      | nan           | xgboost (ueba_full)          | xgboost (base)          |         0.1334 |    0.0000 |               0.0110 |          0.0180 | True                       | True                  |
| paired_tests                | HS1 : apport des indicateurs UEBA      | nan           | lstm (ueba_full)             | lstm (base)             |         0.5839 |    0.0000 |               0.0110 |          0.0180 | True                       | True                  |
| paired_tests                | HS1 : apport des indicateurs UEBA      | nan           | isolation_forest (ueba_full) | isolation_forest (base) |         0.0031 |    0.0000 |               0.0110 |          0.0180 | True                       | True                  |
| paired_tests                | HS1 : apport des indicateurs UEBA      | nan           | autoencoder (ueba_full)      | autoencoder (base)      |         0.0613 |    0.0000 |               0.0110 |          0.0180 | True                       | True                  |
| paired_tests                | Robustesse : sans volume web         | nan           | xgboost (ueba_robust)        | xgboost (base_robust)   |         0.4605 |    0.0000 |               0.0110 |          0.0180 | True                       | True                  |
| paired_tests                | Robustesse : sans volume web         | nan           | lstm (ueba_robust)           | lstm (base_robust)      |         0.3546 |    0.0010 |               0.0110 |          0.0180 | True                       | True                  |
| paired_tests                | Robustesse : sans volume web         | nan           | gru (ueba_robust)            | gru (base_robust)       |         0.3516 |    0.0000 |               0.0110 |          0.0180 | True                       | True                  |
| paired_tests                | Robustesse : sans volume web         | nan           | xgboost (base_robust)        | gru (base_robust)       |         0.0497 |    0.6570 |               1.0000 |          1.0000 | False                      | False                 |
| paired_tests                | Robustesse : sans volume web         | nan           | xgboost (base_robust)        | lstm (base_robust)      |         0.0046 |    0.9860 |               1.0000 |          1.0000 | False                      | False                 |
| paired_tests                | Robustesse : sans volume web         | nan           | xgboost (base)               | xgboost (base_robust)   |         0.5503 |    0.0000 |               0.0110 |          0.0180 | True                       | True                  |
| paired_tests                | Robustesse : sans volume web         | nan           | xgboost (ueba_robust)        | gru (ueba_robust)       |         0.1586 |    0.0020 |               0.0120 |          0.0260 | True                       | True                  |
| paired_tests                | Robustesse : sans volume web         | nan           | xgboost (ueba_robust)        | lstm (ueba_robust)      |         0.1106 |    0.0320 |               0.1600 |          0.3840 | False                      | False                 |
| paired_tests                | Robustesse : sans volume web         | nan           | xgboost (ueba_full)          | xgboost (ueba_robust)   |         0.2232 |    0.0000 |               0.0110 |          0.0180 | True                       | True                  |
| tuned_paired_ensemble_tests | nan                                  | base_robust   | xgboost                      | gru                     |        -0.0108 |    0.7930 |               1.0000 |          1.0000 | False                      | False                 |
| tuned_paired_ensemble_tests | nan                                  | base_robust   | xgboost                      | lstm                    |        -0.0993 |    0.1000 |               0.5460 |          0.8190 | False                      | False                 |
| tuned_paired_ensemble_tests | nan                                  | base_robust   | xgboost + gru                | xgboost                 |         0.2079 |    0.0000 |               0.0070 |          0.0180 | True                       | True                  |
| tuned_paired_ensemble_tests | nan                                  | base_robust   | xgboost + gru                | gru                     |         0.1971 |    0.0000 |               0.0070 |          0.0180 | True                       | True                  |
| tuned_paired_ensemble_tests | nan                                  | base_robust   | xgboost + lstm               | xgboost                 |         0.2510 |    0.0000 |               0.0070 |          0.0180 | True                       | True                  |
| tuned_paired_ensemble_tests | nan                                  | base_robust   | ensemble pondéré             | xgboost                 |         0.1838 |    0.0000 |               0.0070 |          0.0180 | True                       | True                  |
| tuned_paired_ensemble_tests | nan                                  | base_robust   | ensemble pondéré             | xgboost + lstm          |        -0.0672 |    0.0000 |               0.0070 |          0.0180 | True                       | True                  |
| tuned_paired_ensemble_tests | nan                                  | ueba_robust   | xgboost                      | gru                     |         0.1512 |    0.0000 |               0.0070 |          0.0180 | True                       | True                  |
| tuned_paired_ensemble_tests | nan                                  | ueba_robust   | xgboost                      | lstm                    |         0.1139 |    0.0360 |               0.2520 |          0.3960 | False                      | False                 |
| tuned_paired_ensemble_tests | nan                                  | ueba_robust   | xgboost + gru                | xgboost                 |         0.0281 |    0.0910 |               0.5460 |          0.8190 | False                      | False                 |
| tuned_paired_ensemble_tests | nan                                  | ueba_robust   | xgboost + gru                | gru                     |         0.1793 |    0.0000 |               0.0070 |          0.0180 | True                       | True                  |
| tuned_paired_ensemble_tests | nan                                  | ueba_robust   | xgboost + lstm               | xgboost                 |         0.0191 |    0.3540 |               1.0000 |          1.0000 | False                      | False                 |
| tuned_paired_ensemble_tests | nan                                  | ueba_robust   | ensemble pondéré             | xgboost                 |         0.0000 |    1.0000 |               1.0000 |          1.0000 | False                      | False                 |
| tuned_paired_ensemble_tests | nan                                  | ueba_robust   | ensemble pondéré             | xgboost + lstm          |        -0.0191 |    0.3540 |               1.0000 |          1.0000 | False                      | False                 |
