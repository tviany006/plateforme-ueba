# Tests appariés sur modèles réglés et ensembles (fenêtre 10 j)

Configuration Optuna ; scores = rangs centiles moyennés sur 5 graines (42, 43, 44, 45, 46). Ensembles = moyenne des rangs des deux modèles ; ensemble pondéré = poids choisis sur la validation (`weights_xgb_lstm_gru`). Journées communes à tous les modèles. Bootstrap apparié sur les utilisateurs du test (2000 tirages). Correction de Holm-Bonferroni sur l'ensemble des comparaisons du tableau (famille), au seuil de 5 % : `p_holm` est la p-valeur ajustée, `significant_holm` le verdict corrigé. Une p-valeur bootstrap nulle est remplacée par 1 / (n_boot + 1) avant correction. Généré par `python -m experiments.run_tuned_paired_ensemble`.

## Performances sur le test

| feature_set   |   window_size | score            | weights_xgb_lstm_gru   |   validation_auc_pr |   auc_pr |   recall_at_fpr_0.01 |   test_fpr_at_fpr_0.01 |   n_rows |   n_positive |
|:--------------|--------------:|:-----------------|:-----------------------|--------------------:|---------:|---------------------:|-----------------------:|---------:|-------------:|
| base_robust   |            10 | xgboost          |                        |              0.3272 |   0.3212 |               0.6862 |                 0.0100 |    84014 |          239 |
| base_robust   |            10 | gru              |                        |              0.1305 |   0.3320 |               0.8870 |                 0.0091 |    84014 |          239 |
| base_robust   |            10 | lstm             |                        |              0.2107 |   0.4205 |               0.9331 |                 0.0095 |    84014 |          239 |
| base_robust   |            10 | xgboost + gru    |                        |              0.2570 |   0.5291 |               0.8661 |                 0.0089 |    84014 |          239 |
| base_robust   |            10 | xgboost + lstm   |                        |              0.3191 |   0.5722 |               0.8703 |                 0.0091 |    84014 |          239 |
| base_robust   |            10 | ensemble pondéré | (0.9, 0.1, -0.0)       |              0.3647 |   0.5050 |               0.7531 |                 0.0097 |    84014 |          239 |
| ueba_robust   |            10 | xgboost          |                        |              0.7717 |   0.7931 |               0.9540 |                 0.0113 |    84014 |          239 |
| ueba_robust   |            10 | gru              |                        |              0.5240 |   0.6419 |               0.9707 |                 0.0107 |    84014 |          239 |
| ueba_robust   |            10 | lstm             |                        |              0.5153 |   0.6792 |               0.9665 |                 0.0103 |    84014 |          239 |
| ueba_robust   |            10 | xgboost + gru    |                        |              0.6675 |   0.8212 |               0.9833 |                 0.0098 |    84014 |          239 |
| ueba_robust   |            10 | xgboost + lstm   |                        |              0.6576 |   0.8122 |               0.9749 |                 0.0096 |    84014 |          239 |
| ueba_robust   |            10 | ensemble pondéré | (1.0, 0.0, 0.0)        |              0.7717 |   0.7931 |               0.9540 |                 0.0113 |    84014 |          239 |

## Tests appariés (différence d'AUC-PR A − B)

| feature_set   | a                | b              |   delta_auc_pr |   ci_low |   ci_high |   p_value |   n_boot | significant_5pct   |   p_holm | significant_holm   |
|:--------------|:-----------------|:---------------|---------------:|---------:|----------:|----------:|---------:|:-------------------|---------:|:-------------------|
| base_robust   | xgboost          | gru            |        -0.0108 |  -0.1577 |    0.1242 |    0.7930 |     2000 | False              |   1.0000 | False              |
| base_robust   | xgboost          | lstm           |        -0.0993 |  -0.2240 |    0.0142 |    0.1000 |     2000 | False              |   0.5460 | False              |
| base_robust   | xgboost + gru    | xgboost        |         0.2079 |   0.1258 |    0.3211 |    0.0000 |     2000 | True               |   0.0070 | True               |
| base_robust   | xgboost + gru    | gru            |         0.1971 |   0.0878 |    0.3177 |    0.0000 |     2000 | True               |   0.0070 | True               |
| base_robust   | xgboost + lstm   | xgboost        |         0.2510 |   0.1783 |    0.3340 |    0.0000 |     2000 | True               |   0.0070 | True               |
| base_robust   | ensemble pondéré | xgboost        |         0.1838 |   0.1248 |    0.2521 |    0.0000 |     2000 | True               |   0.0070 | True               |
| base_robust   | ensemble pondéré | xgboost + lstm |        -0.0672 |  -0.1137 |   -0.0312 |    0.0000 |     2000 | True               |   0.0070 | True               |
| ueba_robust   | xgboost          | gru            |         0.1512 |   0.0592 |    0.2611 |    0.0000 |     2000 | True               |   0.0070 | True               |
| ueba_robust   | xgboost          | lstm           |         0.1139 |   0.0055 |    0.2233 |    0.0360 |     2000 | True               |   0.2520 | False              |
| ueba_robust   | xgboost + gru    | xgboost        |         0.0281 |  -0.0042 |    0.0792 |    0.0910 |     2000 | False              |   0.5460 | False              |
| ueba_robust   | xgboost + gru    | gru            |         0.1793 |   0.1053 |    0.2862 |    0.0000 |     2000 | True               |   0.0070 | True               |
| ueba_robust   | xgboost + lstm   | xgboost        |         0.0191 |  -0.0309 |    0.0841 |    0.3540 |     2000 | False              |   1.0000 | False              |
| ueba_robust   | ensemble pondéré | xgboost        |         0.0000 |   0.0000 |    0.0000 |    1.0000 |     2000 | False              |   1.0000 | False              |
| ueba_robust   | ensemble pondéré | xgboost + lstm |        -0.0191 |  -0.0841 |    0.0309 |    0.3540 |     2000 | False              |   1.0000 | False              |
