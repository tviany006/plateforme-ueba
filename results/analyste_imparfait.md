# Boucle de retour avec un analyste imparfait

Généré par `python -m experiments.run_analyste_imparfait`. Jeu `ueba_robust`, file de 5 journées, réentraînement tous les 7 jours, XGBoost (configuration Optuna, graine 42). Chaque verdict de l'analyste est inversé avec la probabilité indiquée ; taux fixés à l'avance, 3 tirages d'erreurs par taux. Référence : modèle figé, AUC-PR 0.7872.

## Synthèse par taux d'erreur

|   taux_erreur |   tirages |   auc_pr_moyenne |   auc_pr_min |   auc_pr_max |   ecart_moyen |   tirages_significatifs |   ecart_moyen_non_confirmes |
|--------------:|----------:|-----------------:|-------------:|-------------:|--------------:|------------------------:|----------------------------:|
|          0    |         1 |           0.8155 |       0.8155 |       0.8155 |        0.0283 |                       1 |                      0.0372 |
|          0.05 |         3 |           0.8161 |       0.8107 |       0.8196 |        0.0289 |                       2 |                      0.017  |
|          0.1  |         3 |           0.7976 |       0.7929 |       0.8005 |        0.0104 |                       0 |                     -0.009  |
|          0.2  |         3 |           0.7888 |       0.7837 |       0.792  |        0.0016 |                       0 |                      0.0078 |

`tirages_significatifs` : nombre de tirages où l'écart avec le modèle figé est significatif (bootstrap apparié sur les utilisateurs, 1 000 tirages, p < 0,05).

## Détail par tirage

|   taux_erreur |   tirage |   auc_pr |   auc_pr_non_confirmes |   ecart_vs_fige |   ic_bas |   ic_haut |     p |   ecart_vs_fige_non_confirmes |   ic_bas_nc |   ic_haut_nc |   p_nc |
|--------------:|---------:|---------:|-----------------------:|----------------:|---------:|----------:|------:|------------------------------:|------------:|-------------:|-------:|
|          0    |        0 |   0.8155 |                 0.3923 |          0.0283 |   0.0015 |    0.0688 | 0.032 |                        0.0372 |     -0.0279 |       0.1374 |  0.574 |
|          0.05 |        0 |   0.8196 |                 0.4865 |          0.0324 |   0.0062 |    0.0716 | 0.014 |                       -0.009  |     -0.0769 |       0.0636 |  0.632 |
|          0.05 |        1 |   0.8107 |                 0.386  |          0.0235 |   0.0001 |    0.0607 | 0.05  |                        0.0344 |     -0.0381 |       0.1559 |  0.698 |
|          0.05 |        2 |   0.818  |                 0.4948 |          0.0308 |   0.0051 |    0.0722 | 0.02  |                        0.0256 |     -0.043  |       0.1345 |  0.74  |
|          0.1  |        0 |   0.7995 |                 0.4473 |          0.0123 |  -0.0103 |    0.0435 | 0.324 |                       -0.045  |     -0.1615 |       0.0742 |  0.328 |
|          0.1  |        1 |   0.8005 |                 0.4011 |          0.0132 |  -0.0088 |    0.048  | 0.332 |                        0.0294 |     -0.046  |       0.1493 |  0.766 |
|          0.1  |        2 |   0.7929 |                 0.3592 |          0.0057 |  -0.0113 |    0.0302 | 0.506 |                       -0.0115 |     -0.1255 |       0.0968 |  0.718 |
|          0.2  |        0 |   0.7837 |                 0.4408 |         -0.0035 |  -0.0324 |    0.037  | 0.838 |                       -0.0224 |     -0.0966 |       0.0712 |  0.446 |
|          0.2  |        1 |   0.7907 |                 0.4896 |          0.0035 |  -0.0205 |    0.0319 | 0.838 |                        0.0263 |     -0.053  |       0.1366 |  0.792 |
|          0.2  |        2 |   0.792  |                 0.479  |          0.0048 |  -0.0205 |    0.0373 | 0.646 |                        0.0194 |     -0.0666 |       0.1181 |  0.882 |
