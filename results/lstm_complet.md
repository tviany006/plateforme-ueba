# LSTM sur toutes les fenêtres d'entraînement

Généré par `python -m experiments.run_lstm_complet`. Jeu `ueba_robust`, configuration LSTM : optuna (réglée avec le sous-échantillon, non réglée de nouveau), 5 graines (42 à 46).

## Résultats (moyenne sur 5 graines)

| modele         |   fenetres |   auc_pr_validation |   auc_pr_test |   ecart_type_test |   rappel_tfp_1pct |   secondes |
|:---------------|-----------:|--------------------:|--------------:|------------------:|------------------:|-----------:|
| lstm (50 000)  |      50000 |              0.4771 |        0.5994 |            0.0553 |            0.8828 |    85.2527 |
| lstm (complet) |     181289 |              0.4416 |        0.4957 |            0.0809 |            0.8745 |   133.525  |

XGBoost (5 graines, scores moyennés) : AUC-PR de validation 0.7737.
Règle de choix (meilleure AUC-PR de validation) entre XGBoost et le LSTM complet : **XGBoost**.

## Test apparié XGBoost − LSTM complet (journées communes du test, bootstrap sur les utilisateurs)

|   journees |   delta_auc_pr |   ci_low |   ci_high |   p_value |   n_boot |
|-----------:|---------------:|---------:|----------:|----------:|---------:|
|      84014 |         0.1027 |  -0.0237 |    0.2475 |      0.12 |     2000 |
