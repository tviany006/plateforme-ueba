# Optimisation des hyperparamètres — jeu `ueba_robust`, fenêtre séquentielle 20 j

Optuna (TPE, graine 42), objectif : AUC-PR de la validation sur scores bruts. Premier essai = paramètres par défaut du benchmark. Le test n'est pas lu. Budgets : {"logistic_regression": 30, "random_forest": 30, "xgboost": 40, "svm": 30, "isolation_forest": 25, "lof": 20, "one_class_svm": 25, "mlp": 15, "lstm": 12, "gru": 12, "autoencoder": 12} ; plafond 75 min par modèle.

| model   |   default_validation_auc_pr |   best_validation_auc_pr |   n_trials |   minutes | best_params                                                                                                                                                             |
|:--------|----------------------------:|-------------------------:|-----------:|----------:|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| lstm    |                      0.4713 |                   0.6962 |         12 |   14.7090 | {"num_layers": 2, "hidden_size": 64, "dropout": 0.22803499210851796, "learning_rate": 0.0037183641805732083, "weight_decay": 3.972110727381911e-06, "batch_size": 128}  |
| gru     |                      0.4750 |                   0.5320 |         12 |   18.8258 | {"num_layers": 2, "hidden_size": 32, "dropout": 0.29894998940554257, "learning_rate": 0.0069782812651260325, "weight_decay": 1.8427970406864558e-06, "batch_size": 256} |
