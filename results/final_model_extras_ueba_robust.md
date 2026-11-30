# Analyses complémentaires du modèle final (jeu `ueba_robust`)

Généré par `python -m experiments.run_final_model_extras`. Aucun choix n'est fait d'après le test.

## 1. Intervalles de confiance (bootstrap sur les utilisateurs du test, 1 000 tirages)

| score                         |   auc_pr | auc_pr_ic95   | rappel_tfp_1pct_ic95   | precision_tfp_1pct_ic95   |
|:------------------------------|---------:|:--------------|:-----------------------|:--------------------------|
| modèle final                  |   0.7931 | 0.638–0.901   | 0.852–1.000            | 0.101–0.285               |
| xgboost                       |   0.7931 | 0.638–0.901   | nan                    | nan                       |
| lstm                          |   0.6792 | 0.476–0.843   | nan                    | nan                       |
| gru                           |   0.6419 | 0.449–0.787   | nan                    | nan                       |
| xgboost + lstm (a posteriori) |   0.8122 | 0.644–0.936   | nan                    | nan                       |

## 2. Temps de calcul (une graine, CPU)

Le modèle final moyenne 5 graines par modèle : l'entraînement complet coûte environ 5 fois ces durées.

| modele   |   entrainement_s | journee    |   utilisateurs_du_jour |   score_d_une_journee_ms |   n_train |
|:---------|-----------------:|:-----------|-----------------------:|-------------------------:|----------:|
| xgboost  |             8.61 | 2011-01-05 |                    888 |                     6.11 |    190289 |
| lstm     |            52.82 | 2011-01-05 |                    888 |                    16.58 |    181289 |
| gru      |           134.88 | 2011-01-05 |                    888 |                    22.35 |    181289 |

## 3. Alertes avant la première journée malveillante

8 initiés sur 16 reçoivent au moins une alerte (seuil TFP 1 %) avant leur première journée étiquetée malveillante. Selon les labels, ce sont des fausses alertes ; la comparaison des variables indique si elles ressemblent davantage aux journées normales ou aux journées malveillantes.

| initie   |   scenario | premiere_journee_malveillante   |   journees_avant |   alertes_avant | premiere_alerte_avant   |
|:---------|-----------:|:--------------------------------|-----------------:|----------------:|:------------------------|
| HBO0413  |          2 | 2011-02-14                      |               30 |              23 | 2011-01-03              |
| NWT0098  |          2 | 2011-02-07                      |               25 |              19 | 2011-01-03              |
| CQW0652  |          2 | 2011-02-18                      |               34 |              18 | 2011-01-03              |
| PPF0435  |          1 | 2011-02-09                      |               27 |               5 | 2011-01-27              |
| DCH0843  |          1 | 2011-02-04                      |               25 |               3 | 2011-01-27              |
| KLH0596  |          1 | 2011-02-12                      |               30 |               3 | 2011-02-02              |
| WDD0366  |          1 | 2011-02-24                      |               38 |               2 | 2011-02-22              |
| MAR0955  |          1 | 2011-02-08                      |               27 |               1 | 2011-02-05              |
| IKR0401  |          2 | 2011-01-03                      |                0 |               0 |                         |
| FSC0601  |          2 | 2011-01-18                      |               11 |               0 |                         |
| FMG0527  |          1 | 2011-01-05                      |                2 |               0 |                         |
| CCL0068  |          2 | 2011-01-03                      |                0 |               0 |                         |
| CEJ0109  |          2 | 2011-02-07                      |               25 |               0 |                         |
| JRG0207  |          1 | 2011-01-19                      |               12 |               0 |                         |
| JLM0364  |          3 | 2011-04-28                      |               82 |               0 |                         |
| MDH0580  |          2 | 2011-01-04                      |                1 |               0 |                         |

Moyenne de quelques variables UEBA :

| variable                        |   journees_normales_non_alertees |   alertes_avant_attaque |   journees_malveillantes |
|:--------------------------------|---------------------------------:|------------------------:|-------------------------:|
| n_http_job_search               |                            1.622 |                   2.378 |                    2.381 |
| n_http_job_search_z30           |                            0.021 |                   0.364 |                    0.227 |
| n_device_connect_z30            |                           -0.002 |                   0.573 |                    0.350 |
| n_device_connect_ratio_med      |                            0.122 |                   1.432 |                    1.020 |
| n_file_events_z30               |                            0.001 |                   0.650 |                    0.251 |
| n_email_external_z30            |                            0.005 |                  -0.019 |                    0.050 |
| late_end_hours                  |                            0.094 |                   0.300 |                    0.196 |
| n_device_outside_personal_hours |                            0.010 |                   0.811 |                    0.117 |

## 4. Rareté des labels : XGBoost avec k initiés connus

Tous les négatifs du train sont conservés ; seuls les positifs de k initiés tirés au hasard le sont (5 tirages par k, configuration Optuna). Critère : validation ; le test n'est donné qu'en lecture.

|   inities_connus |   journees_positives_train_mean |   journees_positives_train_std |   auc_pr_validation_mean |   auc_pr_validation_std |   auc_pr_test_mean |   auc_pr_test_std |
|-----------------:|--------------------------------:|-------------------------------:|-------------------------:|------------------------:|-------------------:|------------------:|
|           2.0000 |                         26.6000 |                        20.5012 |                   0.1201 |                  0.0844 |             0.0291 |            0.0160 |
|           5.0000 |                         56.4000 |                        17.6437 |                   0.2626 |                  0.1305 |             0.2637 |            0.1623 |
|          10.0000 |                        138.2000 |                        43.5970 |                   0.5282 |                  0.0789 |             0.5506 |            0.1539 |
|          20.0000 |                        240.8000 |                        26.8645 |                   0.6625 |                  0.0992 |             0.7317 |            0.0268 |
|          36.0000 |                        464.0000 |                       nan      |                   0.7810 |                nan      |             0.7891 |          nan      |
