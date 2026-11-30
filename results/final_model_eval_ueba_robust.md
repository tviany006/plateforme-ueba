# Modèle final — évaluation par scénario et terrain (jeu `ueba_robust`)

Modèle final : ensemble pondéré des rangs XGBoost, LSTM et GRU (fenêtre 10 j), poids (xgboost, lstm, gru) = (1.0, 0.0, 0.0) choisis sur la validation ; configurations Optuna, 5 graines par modèle. La ligne « xgboost + lstm (a posteriori) » est la moyenne simple retenue un temps d'après le test : analyse a posteriori. Test : 84014 journées-utilisateur, 239 malveillantes, 137 jours. Généré par `python -m experiments.run_final_model_eval`.

## Par scénario

Un scénario avec moins de 10 journées positives ou un seul initié au test n'est pas interprétable statistiquement.

| score                         |   scenario |   journees_positives |   inities |   auc_pr |   rappel_tfp_1pct |
|:------------------------------|-----------:|---------------------:|----------:|---------:|------------------:|
| xgboost                       |          1 |                   16 |         7 |   0.7986 |            1.0000 |
| xgboost                       |          2 |                  221 |         8 |   0.7767 |            0.9502 |
| xgboost                       |          3 |                    2 |         1 |   0.2637 |            1.0000 |
| lstm                          |          1 |                   16 |         7 |   0.5885 |            1.0000 |
| lstm                          |          2 |                  221 |         8 |   0.6478 |            0.9638 |
| lstm                          |          3 |                    2 |         1 |   0.0113 |            1.0000 |
| gru                           |          1 |                   16 |         7 |   0.5283 |            1.0000 |
| gru                           |          2 |                  221 |         8 |   0.6024 |            0.9683 |
| gru                           |          3 |                    2 |         1 |   0.0134 |            1.0000 |
| xgboost + lstm (a posteriori) |          1 |                   16 |         7 |   0.8671 |            1.0000 |
| xgboost + lstm (a posteriori) |          2 |                  221 |         8 |   0.7897 |            0.9729 |
| xgboost + lstm (a posteriori) |          3 |                    2 |         1 |   0.0814 |            1.0000 |
| modèle final                  |          1 |                   16 |         7 |   0.7986 |            1.0000 |
| modèle final                  |          2 |                  221 |         8 |   0.7767 |            0.9502 |
| modèle final                  |          3 |                    2 |         1 |   0.2637 |            1.0000 |

## Conditions terrain

Délai = jours entre le premier acte réel de l'initié (première journée malveillante du jeu complet, zone tampon comprise) et sa première alerte sur une journée malveillante ; 0 = détecté le jour même, en fin de journée (unité : la journée). `inities_debut_avant_test` : initiés dont le premier acte tombe avant le test (zone tampon). `inities_alertes_avant_premier_acte` : initiés alertés sur une journée antérieure à leur premier acte (fausses alertes au sens des labels, détaillées dans `final_model_extras`).

| score                         | regle                      |   alertes_par_jour_moy |   alertes_par_jour_max |   precision |   rappel_journees |   inities_detectes |   inities_test |   delai_median_jours |   delai_max_jours |   inities_debut_avant_test |   inities_alertes_avant_premier_acte |
|:------------------------------|:---------------------------|-----------------------:|-----------------------:|------------:|------------------:|-------------------:|---------------:|---------------------:|------------------:|---------------------------:|-------------------------------------:|
| xgboost                       | seuil TFP 1 % (validation) |                  8.591 |                     19 |       0.194 |             0.954 |                 16 |             16 |                0.000 |             7.000 |                          2 |                                    8 |
| xgboost                       | budget 5 alertes / jour    |                  4.993 |                      5 |       0.289 |             0.828 |                 16 |             16 |                0.000 |             7.000 |                          2 |                                    6 |
| xgboost                       | budget 10 alertes / jour   |                  9.956 |                     10 |       0.161 |             0.921 |                 16 |             16 |                0.000 |             7.000 |                          2 |                                    8 |
| xgboost                       | budget 20 alertes / jour   |                 19.883 |                     20 |       0.085 |             0.971 |                 16 |             16 |                0.000 |             7.000 |                          2 |                                   10 |
| lstm                          | seuil TFP 1 % (validation) |                  7.978 |                     20 |       0.211 |             0.967 |                 16 |             16 |                0.000 |             7.000 |                          2 |                                    8 |
| lstm                          | budget 5 alertes / jour    |                  4.993 |                      5 |       0.243 |             0.695 |                 16 |             16 |                0.500 |            16.000 |                          2 |                                    6 |
| lstm                          | budget 10 alertes / jour   |                  9.956 |                     10 |       0.164 |             0.937 |                 16 |             16 |                0.000 |             7.000 |                          2 |                                    9 |
| lstm                          | budget 20 alertes / jour   |                 19.883 |                     20 |       0.086 |             0.979 |                 16 |             16 |                0.000 |             7.000 |                          2 |                                   12 |
| gru                           | seuil TFP 1 % (validation) |                  8.226 |                     19 |       0.206 |             0.971 |                 16 |             16 |                0.000 |             7.000 |                          2 |                                    9 |
| gru                           | budget 5 alertes / jour    |                  4.993 |                      5 |       0.260 |             0.745 |                 16 |             16 |                0.500 |            13.000 |                          2 |                                    6 |
| gru                           | budget 10 alertes / jour   |                  9.956 |                     10 |       0.159 |             0.908 |                 16 |             16 |                0.000 |             7.000 |                          2 |                                   10 |
| gru                           | budget 20 alertes / jour   |                 19.883 |                     20 |       0.087 |             0.992 |                 16 |             16 |                0.000 |             7.000 |                          2 |                                   10 |
| xgboost + lstm (a posteriori) | seuil TFP 1 % (validation) |                  7.591 |                     19 |       0.224 |             0.975 |                 16 |             16 |                0.000 |             7.000 |                          2 |                                    9 |
| xgboost + lstm (a posteriori) | budget 5 alertes / jour    |                  4.993 |                      5 |       0.287 |             0.820 |                 16 |             16 |                0.000 |            13.000 |                          2 |                                    6 |
| xgboost + lstm (a posteriori) | budget 10 alertes / jour   |                  9.956 |                     10 |       0.164 |             0.937 |                 16 |             16 |                0.000 |             7.000 |                          2 |                                    8 |
| xgboost + lstm (a posteriori) | budget 20 alertes / jour   |                 19.883 |                     20 |       0.087 |             0.992 |                 16 |             16 |                0.000 |             7.000 |                          2 |                                   10 |
| modèle final                  | seuil TFP 1 % (validation) |                  8.591 |                     19 |       0.194 |             0.954 |                 16 |             16 |                0.000 |             7.000 |                          2 |                                    8 |
| modèle final                  | budget 5 alertes / jour    |                  4.993 |                      5 |       0.289 |             0.828 |                 16 |             16 |                0.000 |             7.000 |                          2 |                                    6 |
| modèle final                  | budget 10 alertes / jour   |                  9.956 |                     10 |       0.161 |             0.921 |                 16 |             16 |                0.000 |             7.000 |                          2 |                                    8 |
| modèle final                  | budget 20 alertes / jour   |                 19.883 |                     20 |       0.085 |             0.971 |                 16 |             16 |                0.000 |             7.000 |                          2 |                                   10 |
