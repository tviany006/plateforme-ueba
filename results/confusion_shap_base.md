# Matrices de confusion et SHAP — jeu `base`

Meilleur modèle de chaque famille (AUC-PR moyenne sur graines), graine 42. Généré par `python -m experiments.run_confusion_shap`.

## Matrices de confusion (test)

| feature_set   | family        | model   | params_source   | threshold                  |   TP |   FP |   FN |    TN |
|:--------------|:--------------|:--------|:----------------|:---------------------------|-----:|-----:|-----:|------:|
| base          | ml_classique  | xgboost | optuna          | seuil F2 (validation)      |  197 |   71 |   42 | 83704 |
| base          | ml_classique  | xgboost | optuna          | seuil TFP 1 % (validation) |  224 |  690 |   15 | 83085 |
| base          | deep_learning | lstm    | optuna          | seuil F2 (validation)      |  233 |  895 |    6 | 82880 |
| base          | deep_learning | lstm    | optuna          | seuil TFP 1 % (validation) |  194 |  400 |   45 | 83375 |

## SHAP — 12 premières variables par modèle

En orange dans la figure : variables de volume web (artefact documenté dans `results/web_volume_audit.md`).

### `xgboost` — part du volume web : 38.6%

| family       | model   | variable                |   mean_abs_shap |   mean_abs_shap_positives | volume_web   |   share |
|:-------------|:--------|:------------------------|----------------:|--------------------------:|:-------------|--------:|
| ml_classique | xgboost | n_http                  |          2.6547 |                    3.9437 | True         |  0.3856 |
| ml_classique | xgboost | n_device_disconnect     |          2.0335 |                    2.2599 | False        |  0.2954 |
| ml_classique | xgboost | n_logon                 |          0.3822 |                    0.4417 | False        |  0.0555 |
| ml_classique | xgboost | n_file_events           |          0.3104 |                    0.4203 | False        |  0.0451 |
| ml_classique | xgboost | n_logoff                |          0.2779 |                    0.2167 | False        |  0.0404 |
| ml_classique | xgboost | n_email                 |          0.2435 |                    0.2401 | False        |  0.0354 |
| ml_classique | xgboost | n_device_connect        |          0.2325 |                    0.3136 | False        |  0.0338 |
| ml_classique | xgboost | n_attachments           |          0.1920 |                    0.2324 | False        |  0.0279 |
| ml_classique | xgboost | ratio_off_hours_logon   |          0.1633 |                    0.1520 | False        |  0.0237 |
| ml_classique | xgboost | total_email_size        |          0.1456 |                    0.1095 | False        |  0.0212 |
| ml_classique | xgboost | n_http_distinct_domains |          0.1446 |                    0.1639 | False        |  0.0210 |
| ml_classique | xgboost | n_pcs_used              |          0.1036 |                    0.1035 | False        |  0.0151 |

### `lstm` — part du volume web : 2.8%

| family        | model   | variable                |   mean_abs_shap |   mean_abs_shap_positives | volume_web   |   share |
|:--------------|:--------|:------------------------|----------------:|--------------------------:|:-------------|--------:|
| deep_learning | lstm    | n_device_disconnect     |          0.1828 |                    0.2702 | False        |  0.3403 |
| deep_learning | lstm    | n_device_connect        |          0.1631 |                    0.2452 | False        |  0.3036 |
| deep_learning | lstm    | n_pcs_used              |          0.0366 |                    0.0360 | False        |  0.0682 |
| deep_learning | lstm    | n_logoff                |          0.0311 |                    0.0304 | False        |  0.0579 |
| deep_learning | lstm    | n_file_events           |          0.0240 |                    0.0148 | False        |  0.0446 |
| deep_learning | lstm    | n_logon                 |          0.0202 |                    0.0212 | False        |  0.0376 |
| deep_learning | lstm    | n_http_distinct_domains |          0.0200 |                    0.0240 | False        |  0.0373 |
| deep_learning | lstm    | n_http                  |          0.0151 |                    0.0199 | True         |  0.0281 |
| deep_learning | lstm    | total_email_size        |          0.0131 |                    0.0093 | False        |  0.0243 |
| deep_learning | lstm    | ratio_off_hours_logon   |          0.0108 |                    0.0111 | False        |  0.0201 |
| deep_learning | lstm    | n_email                 |          0.0108 |                    0.0112 | False        |  0.0201 |
| deep_learning | lstm    | n_attachments           |          0.0096 |                    0.0123 | False        |  0.0179 |
