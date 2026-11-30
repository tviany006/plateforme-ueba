# Audit du signal « volume web » (CERT r4.2)

Généré par `python -m experiments.run_web_volume_audit`. Découpage 55/15/30 avec zone tampon de 14 jours (identique au benchmark).

## 1. Stabilité du volume web journalier

`part_n_http_change` : part des journées où `n_http` diffère de la journée précédente du même utilisateur. `ecart_median_si_change` : écart absolu médian lorsque le volume change.

| partition   | journées                  |      n |   part_n_http_change |   ecart_median_si_change |
|:------------|:--------------------------|-------:|---------------------:|-------------------------:|
| train       | normales                  | 189825 |               0.0043 |                  95.0000 |
| train       | malveillantes (toutes)    |    464 |               0.7349 |                   3.0000 |
| train       | malveillantes, scénario 1 |     46 |               0.9565 |                   3.0000 |
| train       | malveillantes, scénario 2 |    406 |               0.7020 |                   3.0000 |
| train       | malveillantes, scénario 3 |     12 |               1.0000 |                   4.5000 |
| validation  | normales                  |  39881 |               0.0058 |                  41.0000 |
| validation  | malveillantes (toutes)    |    186 |               0.7473 |                   4.0000 |
| validation  | malveillantes, scénario 1 |     17 |               1.0000 |                   5.0000 |
| validation  | malveillantes, scénario 2 |    165 |               0.7152 |                   3.0000 |
| validation  | malveillantes, scénario 3 |      4 |               1.0000 |                   4.5000 |
| test        | normales                  |  83775 |               0.0044 |                  95.0000 |
| test        | malveillantes (toutes)    |    239 |               0.7029 |                   3.0000 |
| test        | malveillantes, scénario 1 |     16 |               1.0000 |                   1.0000 |
| test        | malveillantes, scénario 2 |    221 |               0.6787 |                   4.0000 |
| test        | malveillantes, scénario 3 |      2 |               1.0000 |                   7.0000 |

## 2. Règle à une variable, sans apprentissage (test)

Score = écart absolu de `n_http` à la veille. IC 95 % : 500 tirages bootstrap des utilisateurs du test.

| score                   |   auc_pr | auc_pr_ic95   |   auc_roc |   prevalence |
|:------------------------|---------:|:--------------|----------:|-------------:|
| écart |n_http − veille| |   0.1406 | 0.065–0.209   |    0.8478 |       0.0028 |
| n_http changé (0/1)     |   0.2195 | 0.104–0.310   |    0.8492 |       0.0028 |

## 3. Contributions SHAP de XGBoost sur le test

TreeSHAP exact (`pred_contribs`). `part_shap` : part de la somme des |SHAP| moyens sur tout le test ; `part_shap_positifs` : idem sur les journées malveillantes. Dix premières variables par jeu.

### `base` — part des variables de volume web sur les positifs : 42.7%

| variable                |   shap_abs_moyen |   part_shap |   shap_abs_moyen_positifs |   part_shap_positifs | volume_web   |
|:------------------------|-----------------:|------------:|--------------------------:|---------------------:|:-------------|
| n_device_disconnect     |           1.7588 |      0.2577 |                    2.5378 |               0.2325 | False        |
| n_http                  |           1.5898 |      0.2330 |                    4.6651 |               0.4275 | True         |
| n_email                 |           0.6765 |      0.0991 |                    0.5580 |               0.0511 | False        |
| n_logoff                |           0.4670 |      0.0684 |                    0.2719 |               0.0249 | False        |
| n_logon                 |           0.4318 |      0.0633 |                    0.5465 |               0.0501 | False        |
| n_http_distinct_domains |           0.3891 |      0.0570 |                    0.4693 |               0.0430 | False        |
| total_email_size        |           0.3594 |      0.0527 |                    0.2606 |               0.0239 | False        |
| ratio_off_hours_logon   |           0.2838 |      0.0416 |                    0.2570 |               0.0235 | False        |
| n_file_events           |           0.2602 |      0.0381 |                    0.5191 |               0.0476 | False        |
| n_attachments           |           0.2174 |      0.0319 |                    0.3105 |               0.0285 | False        |

### `ueba_full` — part des variables de volume web sur les positifs : 62.1%

| variable                      |   shap_abs_moyen |   part_shap |   shap_abs_moyen_positifs |   part_shap_positifs | volume_web   |
|:------------------------------|-----------------:|------------:|--------------------------:|---------------------:|:-------------|
| n_http_z30                    |           1.7507 |      0.1796 |                    2.6859 |               0.1188 | True         |
| n_device_disconnect_ratio_med |           0.5155 |      0.0529 |                    0.5290 |               0.0234 | False        |
| n_file_events_z30             |           0.4900 |      0.0503 |                    0.4877 |               0.0216 | False        |
| first_logon_hour              |           0.4699 |      0.0482 |                    0.4034 |               0.0179 | False        |
| last_activity_hour            |           0.4029 |      0.0413 |                    0.2849 |               0.0126 | False        |
| n_device_disconnect           |           0.3835 |      0.0393 |                    0.5381 |               0.0238 | False        |
| n_device_disconnect_z30       |           0.3666 |      0.0376 |                    0.2482 |               0.0110 | False        |
| total_email_size              |           0.2911 |      0.0299 |                    0.2197 |               0.0097 | False        |
| n_device_connect_ratio_med    |           0.2806 |      0.0288 |                    0.5291 |               0.0234 | False        |
| n_email_z30                   |           0.2395 |      0.0246 |                    0.3552 |               0.0157 | False        |
