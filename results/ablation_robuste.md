# Ablation des familles UEBA sans volume web

Généré par `python -m experiments.run_ablation_robuste`. XGBoost, paramètres par défaut identiques pour tous les jeux, scores moyennés sur 5 graines (42 à 46). Chaque jeu ajoute une famille au précédent ; les quatre variables de volume web (`n_http`, `n_http_z30`, `n_http_ratio_med`, `n_http_peer_dev`) sont absentes partout.

## AUC-PR par jeu

| jeu                 | famille                             |   variables |   auc_pr_validation |   auc_pr_test |   auc_pr_test_ecart_type_graines |
|:--------------------|:------------------------------------|------------:|--------------------:|--------------:|---------------------------------:|
| base_robust         | compteurs de base                   |          11 |              0.3291 |        0.3103 |                           0.0082 |
| ueba_profile_robust | + profil personnel et horaires      |          38 |              0.6862 |        0.6809 |                           0.0073 |
| ueba_peers_robust   | + groupes de pairs                  |          49 |              0.6859 |        0.685  |                           0.0064 |
| ueba_robust         | + contenu (web, courriel, fichiers) |          63 |              0.7554 |        0.7684 |                           0.0061 |

## Apport de chaque famille (test, bootstrap apparié sur les utilisateurs, 2 000 tirages)

| comparaison                | a                   | b                   |   delta_auc_pr |   ci_low |   ci_high |   p_value |   n_boot |   p_holm | significant_holm   |
|:---------------------------|:--------------------|:--------------------|---------------:|---------:|----------:|----------:|---------:|---------:|:-------------------|
| apport du profil personnel | ueba_profile_robust | base_robust         |         0.3706 |   0.2653 |    0.4934 |      0    |     2000 |    0.002 | True               |
| apport des pairs           | ueba_peers_robust   | ueba_profile_robust |         0.004  |  -0.0206 |    0.0274 |      0.76 |     2000 |    0.76  | False              |
| apport du contenu          | ueba_robust         | ueba_peers_robust   |         0.0834 |   0.027  |    0.1366 |      0.01 |     2000 |    0.02  | True               |
| apport total               | ueba_robust         | base_robust         |         0.4581 |   0.3485 |    0.5897 |      0    |     2000 |    0.002 | True               |

Correction de Holm sur les quatre comparaisons, au seuil de 5 %.
