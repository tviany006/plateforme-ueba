# Pondération des positifs de XGBoost choisie sur la validation

Configuration Optuna de chaque jeu, 5 graines (42, 43, 44, 45, 46). Critère : AUC-PR moyenne de validation ; le test n'est donné qu'en lecture. Généré par `python -m experiments.run_class_weight_validation`.

| feature_set   | ponderation            | scale_pos_weight   |   auc_pr_validation_mean |   auc_pr_validation_std |   auc_pr_test_mean |   auc_pr_test_std | choisie_sur_validation   |
|:--------------|:-----------------------|:-------------------|-------------------------:|------------------------:|-------------------:|------------------:|:-------------------------|
| base          | aucune (1)             | 1.0                |                   0.8476 |                  0.0018 |             0.8489 |            0.0022 | True                     |
| base          | racine du rapport      | 20.23              |                   0.8273 |                  0.0054 |             0.8324 |            0.0020 | False                    |
| base          | rapport complet (auto) | auto               |                   0.6918 |                  0.0073 |             0.7411 |            0.0043 | False                    |
| base_robust   | aucune (1)             | 1.0                |                   0.3257 |                  0.0088 |             0.3180 |            0.0053 | True                     |
| base_robust   | racine du rapport      | 20.23              |                   0.2982 |                  0.0053 |             0.2885 |            0.0076 | False                    |
| base_robust   | rapport complet (auto) | auto               |                   0.2497 |                  0.0071 |             0.2346 |            0.0058 | False                    |
| ueba_robust   | aucune (1)             | 1.0                |                   0.7668 |                  0.0089 |             0.7872 |            0.0057 | True                     |
| ueba_robust   | racine du rapport      | 20.23              |                   0.7471 |                  0.0061 |             0.7841 |            0.0025 | False                    |
| ueba_robust   | rapport complet (auto) | auto               |                   0.6900 |                  0.0057 |             0.7773 |            0.0046 | False                    |
