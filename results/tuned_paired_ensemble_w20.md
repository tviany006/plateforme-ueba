# Tests appariés sur modèles réglés et ensembles (fenêtre 20 j)

Configuration Optuna ; scores = rangs centiles moyennés sur 5 graines (42, 43, 44, 45, 46). Ensembles = moyenne des rangs des deux modèles ; ensemble pondéré = poids choisis sur la validation (`weights_xgb_lstm_gru`). Journées communes à tous les modèles. Bootstrap apparié sur les utilisateurs du test (2000 tirages). Correction de Holm-Bonferroni sur l'ensemble des comparaisons du tableau (famille), au seuil de 5 % : `p_holm` est la p-valeur ajustée, `significant_holm` le verdict corrigé. Une p-valeur bootstrap nulle est remplacée par 1 / (n_boot + 1) avant correction. Généré par `python -m experiments.run_tuned_paired_ensemble`.

## Performances sur le test

| feature_set   |   window_size | score            | weights_xgb_lstm_gru   |   validation_auc_pr |   auc_pr |   recall_at_fpr_0.01 |   test_fpr_at_fpr_0.01 |   n_rows |   n_positive |
|:--------------|--------------:|:-----------------|:-----------------------|--------------------:|---------:|---------------------:|-----------------------:|---------:|-------------:|
| ueba_robust   |            20 | xgboost          |                        |              0.7717 |   0.7931 |               0.9540 |                 0.0113 |    84014 |          239 |
| ueba_robust   |            20 | gru              |                        |              0.4954 |   0.6354 |               0.9874 |                 0.0107 |    84014 |          239 |
| ueba_robust   |            20 | lstm             |                        |              0.6633 |   0.7424 |               0.9833 |                 0.0111 |    84014 |          239 |
| ueba_robust   |            20 | xgboost + gru    |                        |              0.6854 |   0.8155 |               0.9749 |                 0.0093 |    84014 |          239 |
| ueba_robust   |            20 | xgboost + lstm   |                        |              0.7542 |   0.8466 |               0.9916 |                 0.0091 |    84014 |          239 |
| ueba_robust   |            20 | ensemble pondéré | (0.9, 0.1, -0.0)       |              0.7860 |   0.8419 |               0.9707 |                 0.0103 |    84014 |          239 |

## Tests appariés (différence d'AUC-PR A − B)

| feature_set   | a                | b              |   delta_auc_pr |   ci_low |   ci_high |   p_value |   n_boot | significant_5pct   |   p_holm | significant_holm   |
|:--------------|:-----------------|:---------------|---------------:|---------:|----------:|----------:|---------:|:-------------------|---------:|:-------------------|
| ueba_robust   | xgboost          | gru            |         0.1577 |   0.0483 |    0.2628 |    0.0010 |     2000 | True               |   0.0050 | True               |
| ueba_robust   | xgboost          | lstm           |         0.0507 |  -0.0541 |    0.1294 |    0.3160 |     2000 | False              |   0.7350 | False              |
| ueba_robust   | xgboost + gru    | xgboost        |         0.0224 |  -0.0163 |    0.0860 |    0.2450 |     2000 | False              |   0.7350 | False              |
| ueba_robust   | xgboost + gru    | gru            |         0.1801 |   0.1025 |    0.2767 |    0.0000 |     2000 | True               |   0.0035 | True               |
| ueba_robust   | xgboost + lstm   | xgboost        |         0.0535 |   0.0203 |    0.1179 |    0.0010 |     2000 | True               |   0.0050 | True               |
| ueba_robust   | ensemble pondéré | xgboost        |         0.0488 |   0.0275 |    0.0868 |    0.0000 |     2000 | True               |   0.0035 | True               |
| ueba_robust   | ensemble pondéré | xgboost + lstm |        -0.0047 |  -0.0428 |    0.0163 |    0.6490 |     2000 | False              |   0.7350 | False              |
