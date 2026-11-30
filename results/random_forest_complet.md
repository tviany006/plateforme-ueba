# Random Forest sur toutes les journées d'entraînement

Généré par `python -m experiments.run_random_forest_complet`. Jeu `ueba_robust`, configuration Random Forest : optuna (réglée avec le sous-échantillon de 50 000 journées, non réglée de nouveau). Aucun choix n'en dépend.

## Stabilité (10 graines)

| modele                  |   journees |   auc_pr_validation |   auc_pr_test |   ecart_type_test |   rappel_tfp_1pct |   secondes |
|:------------------------|-----------:|--------------------:|--------------:|------------------:|------------------:|-----------:|
| random_forest (50 000)  |      50000 |              0.7076 |        0.6381 |            0.0053 |            0.8653 |    19.1634 |
| random_forest (complet) |     190289 |              0.779  |        0.7448 |            0.0027 |            0.9159 |    89.901  |

## Tests appariés sur le test (modèles moyennés sur 5 graines, bootstrap sur les utilisateurs)

| a                       | b                       |   auc_pr_a |   auc_pr_b |   delta_auc_pr |   ci_low |   ci_high |   p_value |   n_boot | significant_5pct   |   p_holm | significant_holm   |
|:------------------------|:------------------------|-----------:|-----------:|---------------:|---------:|----------:|----------:|---------:|:-------------------|---------:|:-------------------|
| xgboost                 | random_forest (complet) |     0.7931 |     0.7484 |         0.0447 |  -0.0291 |    0.1136 |     0.213 |     2000 | False              |   0.213  | False              |
| xgboost                 | random_forest (50 000)  |     0.7931 |     0.6402 |         0.1529 |   0.0698 |    0.2437 |     0.001 |     2000 | True               |   0.002  | True               |
| random_forest (complet) | random_forest (50 000)  |     0.7484 |     0.6402 |         0.1081 |   0.0776 |    0.1451 |     0     |     2000 | True               |   0.0015 | True               |
