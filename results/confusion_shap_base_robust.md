# Matrices de confusion et SHAP — jeu `base_robust`

Meilleur modèle de chaque famille (AUC-PR moyenne sur graines), graine 42. Généré par `python -m experiments.run_confusion_shap`.

## Matrices de confusion (test)

| feature_set   | family        | model   | params_source   | threshold                  |   TP |   FP |   FN |    TN |
|:--------------|:--------------|:--------|:----------------|:---------------------------|-----:|-----:|-----:|------:|
| base_robust   | ml_classique  | xgboost | optuna          | seuil F2 (validation)      |  162 |  860 |   77 | 82915 |
| base_robust   | ml_classique  | xgboost | optuna          | seuil TFP 1 % (validation) |  143 |  638 |   96 | 83137 |
| base_robust   | deep_learning | gru     | optuna          | seuil F2 (validation)      |  222 | 1616 |   17 | 82159 |
| base_robust   | deep_learning | gru     | optuna          | seuil TFP 1 % (validation) |  131 |  584 |  108 | 83191 |

## SHAP — 12 premières variables par modèle

En orange dans la figure : variables de volume web (artefact documenté dans `results/web_volume_audit.md`).

### `xgboost` — part du volume web : 0.0%

| family       | model   | variable                |   mean_abs_shap |   mean_abs_shap_positives | volume_web   |   share |
|:-------------|:--------|:------------------------|----------------:|--------------------------:|:-------------|--------:|
| ml_classique | xgboost | n_device_disconnect     |          2.2536 |                    2.3391 | False        |  0.4316 |
| ml_classique | xgboost | n_logon                 |          0.4199 |                    0.4709 | False        |  0.0804 |
| ml_classique | xgboost | n_email                 |          0.3689 |                    0.4718 | False        |  0.0707 |
| ml_classique | xgboost | n_http_distinct_domains |          0.3664 |                    0.3599 | False        |  0.0702 |
| ml_classique | xgboost | n_file_events           |          0.3448 |                    0.3651 | False        |  0.0660 |
| ml_classique | xgboost | n_logoff                |          0.3340 |                    0.2415 | False        |  0.0640 |
| ml_classique | xgboost | total_email_size        |          0.3001 |                    0.2420 | False        |  0.0575 |
| ml_classique | xgboost | n_device_connect        |          0.2663 |                    0.3066 | False        |  0.0510 |
| ml_classique | xgboost | n_attachments           |          0.2303 |                    0.2904 | False        |  0.0441 |
| ml_classique | xgboost | ratio_off_hours_logon   |          0.1904 |                    0.1487 | False        |  0.0365 |
| ml_classique | xgboost | n_pcs_used              |          0.1461 |                    0.1433 | False        |  0.0280 |

### `gru` — part du volume web : 0.0%

| family        | model   | variable                |   mean_abs_shap |   mean_abs_shap_positives | volume_web   |   share |
|:--------------|:--------|:------------------------|----------------:|--------------------------:|:-------------|--------:|
| deep_learning | gru     | n_device_disconnect     |          0.2040 |                    0.3326 | False        |  0.3684 |
| deep_learning | gru     | n_device_connect        |          0.1590 |                    0.2583 | False        |  0.2871 |
| deep_learning | gru     | n_pcs_used              |          0.0327 |                    0.0260 | False        |  0.0591 |
| deep_learning | gru     | n_logoff                |          0.0294 |                    0.0286 | False        |  0.0531 |
| deep_learning | gru     | n_file_events           |          0.0268 |                    0.0188 | False        |  0.0485 |
| deep_learning | gru     | total_email_size        |          0.0221 |                    0.0251 | False        |  0.0400 |
| deep_learning | gru     | n_http_distinct_domains |          0.0214 |                    0.0309 | False        |  0.0387 |
| deep_learning | gru     | ratio_off_hours_logon   |          0.0164 |                    0.0264 | False        |  0.0297 |
| deep_learning | gru     | n_logon                 |          0.0163 |                    0.0231 | False        |  0.0295 |
| deep_learning | gru     | n_email                 |          0.0157 |                    0.0185 | False        |  0.0283 |
| deep_learning | gru     | n_attachments           |          0.0097 |                    0.0134 | False        |  0.0175 |
