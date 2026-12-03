# Ensemble non supervisé

Généré par `python -m experiments.run_non_supervise_ensemble`. Configurations Optuna de `ueba_robust`, graine 42 ; aucune étiquette à l'apprentissage ; combinaison fixée à l'avance. Variables d'écart : 45. Hasard (AUC-PR) : 0,0028.

| entrees              | modele                       |   auc_pr_test |   inities_budget_0.1pct |   inities_budget_1pct |   inities_budget_5pct |
|:---------------------|:-----------------------------|--------------:|------------------------:|----------------------:|----------------------:|
| toutes les variables | isolation_forest             |        0.0113 |                  0.0625 |                0.5    |                     1 |
| toutes les variables | lof                          |        0.0744 |                  0.5    |                0.875  |                     1 |
| toutes les variables | autoencoder                  |        0.0741 |                  0.5625 |                0.75   |                     1 |
| toutes les variables | ensemble (moyenne des rangs) |        0.027  |                  0.4375 |                0.875  |                     1 |
| variables d'écart    | isolation_forest             |        0.0166 |                  0.0625 |                0.6875 |                     1 |
| variables d'écart    | lof                          |        0.0731 |                  0.5    |                0.9375 |                     1 |
| variables d'écart    | autoencoder                  |        0.0739 |                  0.5    |                0.6875 |                     1 |
| variables d'écart    | ensemble (moyenne des rangs) |        0.0299 |                  0.375  |                1      |                     1 |
