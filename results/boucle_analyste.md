# Boucle de retour de l'analyste

Généré par `python -m experiments.run_boucle_analyste`. Jeu `ueba_robust`, file quotidienne de 5 journées, réentraînement tous les 7 jours, XGBoost (configuration Optuna, graine 42). Chaque journée du test est notée par le modèle disponible ce jour-là ; l'analyste n'apprend l'étiquette que des journées qu'il examine.

## Résultats par scénario

| scenario                                        |   reentrainements |   auc_pr |   auc_pr_non_confirmes |   precision_journee |   rappel_journees |   inities_detectes |   inities |   delai_median_jours |   enquetes_par_jour |   precision_enquete |   employes_distincts |
|:------------------------------------------------|------------------:|---------:|-----------------------:|--------------------:|------------------:|-------------------:|----------:|---------------------:|--------------------:|--------------------:|---------------------:|
| 1. XGBoost figé                                 |                 0 |   0.7872 |                 0.4632 |              0.2836 |            0.8117 |                 16 |        16 |                    0 |              1.6642 |              0.114  |                   94 |
| 2. XGBoost mis à jour                           |                19 |   0.8155 |                 0.3923 |              0.2909 |            0.8326 |                 16 |        16 |                    0 |              1.708  |              0.1026 |                   93 |
| 3. Sans incident connu, figé (Isolation Forest) |                 0 |   0.0112 |                 0.01   |              0.0117 |            0.0335 |                  8 |        16 |                    0 |              2.1606 |              0.0372 |                  126 |
| 4. Sans incident connu, mis à jour              |                17 |   0.0027 |                 0.0024 |              0.0029 |            0.0084 |                  2 |        16 |                    7 |              4.3796 |              0.0117 |                  403 |

## Tests appariés (bootstrap sur les utilisateurs, 1 000 tirages)

| comparaison                                                                          | portee                       |   ecart_auc_pr |   ic_bas |   ic_haut |     p |
|:-------------------------------------------------------------------------------------|:-----------------------------|---------------:|---------:|----------:|------:|
| 2. XGBoost mis à jour − 1. XGBoost figé                                              | toutes les journées          |         0.0283 |   0.0015 |    0.0688 | 0.032 |
| 2. XGBoost mis à jour − 1. XGBoost figé                                              | initiés non encore confirmés |         0.0372 |  -0.0279 |    0.1374 | 0.574 |
| 4. Sans incident connu, mis à jour − 3. Sans incident connu, figé (Isolation Forest) | toutes les journées          |        -0.0085 |  -0.0178 |   -0.0048 | 0     |
| 4. Sans incident connu, mis à jour − 3. Sans incident connu, figé (Isolation Forest) | initiés non encore confirmés |        -0.0071 |  -0.0195 |   -0.0037 | 0     |

*Initiés non encore confirmés* : on retire les journées d'un initié postérieures à sa première journée malveillante examinée, puisque le redétecter n'apporte plus rien à l'analyste.
