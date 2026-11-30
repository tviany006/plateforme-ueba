# Matrices de confusion et SHAP — jeu `ueba_robust`

Meilleur modèle de chaque famille (AUC-PR moyenne sur graines), graine 42. Généré par `python -m experiments.run_confusion_shap`.

## Matrices de confusion (test)

| feature_set   | family        | model   | params_source   | threshold                  |   TP |   FP |   FN |    TN |
|:--------------|:--------------|:--------|:----------------|:---------------------------|-----:|-----:|-----:|------:|
| ueba_robust   | ml_classique  | xgboost | optuna          | seuil F2 (validation)      |  210 |  301 |   29 | 83474 |
| ueba_robust   | ml_classique  | xgboost | optuna          | seuil TFP 1 % (validation) |  224 |  821 |   15 | 82954 |
| ueba_robust   | deep_learning | lstm    | optuna          | seuil F2 (validation)      |  191 |  297 |   48 | 83478 |
| ueba_robust   | deep_learning | lstm    | optuna          | seuil TFP 1 % (validation) |  221 |  836 |   18 | 82939 |

## SHAP — 12 premières variables par modèle

En orange dans la figure : variables de volume web (artefact documenté dans `results/web_volume_audit.md`).

### `xgboost` — part du volume web : 0.0%

| family       | model   | variable                          |   mean_abs_shap |   mean_abs_shap_positives | volume_web   |   share |
|:-------------|:--------|:----------------------------------|----------------:|--------------------------:|:-------------|--------:|
| ml_classique | xgboost | n_device_disconnect_ratio_med     |          1.4238 |                    1.7302 | False        |  0.1554 |
| ml_classique | xgboost | n_http_job_search                 |          0.7065 |                    0.8315 | False        |  0.0771 |
| ml_classique | xgboost | n_email_ratio_med                 |          0.5994 |                    1.0265 | False        |  0.0654 |
| ml_classique | xgboost | n_device_connect_ratio_med        |          0.5518 |                    0.7952 | False        |  0.0602 |
| ml_classique | xgboost | n_email_z30                       |          0.4668 |                    0.5917 | False        |  0.0509 |
| ml_classique | xgboost | n_http_job_search_z30             |          0.4449 |                    0.5025 | False        |  0.0486 |
| ml_classique | xgboost | n_file_archive_z30                |          0.4271 |                    0.2830 | False        |  0.0466 |
| ml_classique | xgboost | n_http_distinct_domains_ratio_med |          0.3373 |                    0.3820 | False        |  0.0368 |
| ml_classique | xgboost | n_device_connect_z30              |          0.3300 |                    0.3175 | False        |  0.0360 |
| ml_classique | xgboost | n_logon_peer_dev                  |          0.3139 |                    0.3956 | False        |  0.0343 |
| ml_classique | xgboost | n_logon_z30                       |          0.1990 |                    0.2580 | False        |  0.0217 |
| ml_classique | xgboost | first_logon_hour                  |          0.1988 |                    0.2156 | False        |  0.0217 |

### `lstm` — part du volume web : 0.0%

| family        | model   | variable                          |   mean_abs_shap |   mean_abs_shap_positives | volume_web   |   share |
|:--------------|:--------|:----------------------------------|----------------:|--------------------------:|:-------------|--------:|
| deep_learning | lstm    | n_http_job_search_z30             |          0.0263 |                    0.0521 | False        |  0.0571 |
| deep_learning | lstm    | n_device_disconnect_z30           |          0.0187 |                    0.0369 | False        |  0.0408 |
| deep_learning | lstm    | n_http_job_search                 |          0.0180 |                    0.0352 | False        |  0.0392 |
| deep_learning | lstm    | n_http_leak                       |          0.0155 |                    0.0311 | False        |  0.0338 |
| deep_learning | lstm    | n_device_connect_z30              |          0.0153 |                    0.0302 | False        |  0.0332 |
| deep_learning | lstm    | n_email_peer_dev                  |          0.0133 |                    0.0261 | False        |  0.0289 |
| deep_learning | lstm    | n_http_distinct_domains_ratio_med |          0.0128 |                    0.0250 | False        |  0.0278 |
| deep_learning | lstm    | n_file_executable_z30             |          0.0110 |                    0.0203 | False        |  0.0239 |
| deep_learning | lstm    | n_device_disconnect               |          0.0107 |                    0.0196 | False        |  0.0232 |
| deep_learning | lstm    | n_logon_peer_dev                  |          0.0101 |                    0.0191 | False        |  0.0221 |
| deep_learning | lstm    | n_device_disconnect_ratio_med     |          0.0099 |                    0.0192 | False        |  0.0216 |
| deep_learning | lstm    | n_device_connect_ratio_med        |          0.0092 |                    0.0174 | False        |  0.0201 |
