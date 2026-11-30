# Optimisation des hyperparamètres — jeu `ueba_robust`, fenêtre séquentielle 5 j

Optuna (TPE, graine 42), objectif : AUC-PR de la validation sur scores bruts. Premier essai = paramètres par défaut du benchmark. Le test n'est pas lu. Budgets : {"logistic_regression": 30, "random_forest": 30, "xgboost": 40, "svm": 30, "isolation_forest": 25, "lof": 20, "one_class_svm": 25, "mlp": 15, "lstm": 12, "gru": 12, "autoencoder": 12} ; plafond 75 min par modèle.

| model   |   default_validation_auc_pr |   best_validation_auc_pr |   n_trials |   minutes | best_params                                                                                                                                                            |
|:--------|----------------------------:|-------------------------:|-----------:|----------:|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| lstm    |                      0.3076 |                   0.5956 |         12 |    7.0138 | {"num_layers": 2, "hidden_size": 64, "dropout": 0.22803499210851796, "learning_rate": 0.0037183641805732083, "weight_decay": 3.972110727381911e-06, "batch_size": 128} |
| gru     |                      0.3664 |                   0.4940 |         12 |    9.0486 | {"num_layers": 1, "hidden_size": 64, "dropout": 0.12938999080000846, "learning_rate": 0.0021137059440645744, "weight_decay": 8.61257919259488e-06, "batch_size": 128}  |
