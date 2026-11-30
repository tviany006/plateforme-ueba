    # Rapport du benchmark initial à trois modèles — CERT r4.2

## Protocole du benchmark initial

Les résultats utilisent les logs officiels CERT r4.2 et les labels par intervalles
de `answers/insiders.csv`. Le benchmark étendu utilise séparément les journées
positives dérivées des observables d'actions malveillantes ; les prévalences et
les performances des deux conventions de labels ne sont pas directement comparables.
Le test conserve la prévalence réelle des données. Le walk-forward utilise une
calibration sur l'entraînement et un seuil choisi sur une validation temporelle
interne. Le benchmark ponctuel utilise 60 % entraînement, 10 % validation et 30 %
test final.

## Tableau consolidé

| model              | protocol                | feature_set          |   selected_threshold |   auc_pr |   precision |   recall |     f1 |     f2 |   precision_at_10 |
|:-------------------|:------------------------|:---------------------|---------------------:|---------:|------------:|---------:|-------:|-------:|------------------:|
| baseline_off_hours | walk_forward            | base_14              |               0.5833 |   0.0082 |      0.0076 |   0.4799 | 0.0146 | 0.0332 |            0      |
| baseline_profile   | walk_forward            | base_14              |               0.5667 |   0.0176 |      0.0111 |   0.077  | 0.0184 | 0.0322 |            0.05   |
| baseline_volume    | walk_forward            | base_14              |               0.5417 |   0.0097 |      0.0086 |   0.3855 | 0.0168 | 0.0394 |            0      |
| ensemble           | walk_forward            | base_14              |               0.5667 |   0.0202 |      0.0204 |   0.1461 | 0.0291 | 0.0509 |            0.0167 |
| isolation_forest   | walk_forward            | base_14              |               0.5    |   0.0199 |      0.0192 |   0.3268 | 0.0363 | 0.0774 |            0.0167 |
| kmeans_peer_group  | walk_forward            | base_14              |               0.5667 |   0.0165 |      0.0214 |   0.2278 | 0.036  | 0.0687 |            0      |
| lstm_autoencoder   | walk_forward            | base_14              |               0.6417 |   0.0196 |      0.0176 |   0.0516 | 0.0247 | 0.0344 |            0.0167 |
| isolation_forest   | holdout_validation_test | base_14              |               0.5    |   0.0106 |      0.0101 |   0.2964 | 0.0194 | 0.0443 |            0      |
| kmeans_peer_group  | holdout_validation_test | base_14              |               0.5    |   0.0096 |      0.0127 |   0.2577 | 0.0243 | 0.0532 |            0      |
| lstm_autoencoder   | holdout_validation_test | base_14              |               0.5    |   0.0101 |      0.0039 |   0.0387 | 0.007  | 0.0138 |            0.1    |
| isolation_forest   | holdout_validation_test | base_plus_context_20 |               0.5    |   0.0103 |      0.0078 |   0.1521 | 0.0148 | 0.0323 |            0      |
| kmeans_peer_group  | holdout_validation_test | base_plus_context_20 |               0.9    |   0.0084 |      0.006  |   0.0052 | 0.0056 | 0.0053 |            0      |
| lstm_autoencoder   | holdout_validation_test | base_plus_context_20 |               0.9    |   0.0322 |      0.3111 |   0.0722 | 0.1172 | 0.0853 |            0.1    |

## Analyse SOC Precision@10/@50

Ces métriques indiquent la proportion de labels positifs parmi les alertes les
plus prioritaires sur l'ensemble du test (normal et menace). Elles ne remplacent
pas l'AUC-PR et ne constituent pas une preuve automatique d'incident.

| model                                  |   observations |   precision_at_10 |   precision_at_50 |   alerts |   positives |   detected_positives |   detection_rate |
|:---------------------------------------|---------------:|------------------:|------------------:|---------:|------------:|---------------------:|-----------------:|
| base_14:isolation_forest               |          90598 |               0   |              0    |    11440 |         388 |                  115 |           0.2964 |
| base_14:kmeans_peer_group              |          90598 |               0   |              0    |     7849 |         388 |                  100 |           0.2577 |
| base_14:lstm_autoencoder               |          90598 |               0   |              0    |     3883 |         388 |                   15 |           0.0387 |
| base_plus_context_20:isolation_forest  |          90598 |               0   |              0    |     7590 |         388 |                   59 |           0.1521 |
| base_plus_context_20:kmeans_peer_group |          90598 |               0   |              0.02 |      332 |         388 |                    2 |           0.0052 |
| base_plus_context_20:lstm_autoencoder  |          90598 |               0.5 |              0.36 |       90 |         388 |                   28 |           0.0722 |

## Audit des valeurs absentes

| model                                  | scenario   |   lignes |   auc_pr_nan |   ttd_non_disponible |
|:---------------------------------------|:-----------|---------:|-------------:|---------------------:|
| base_14:isolation_forest               | normal     |    90210 |            1 |                    0 |
| base_14:isolation_forest               | r4.2-1     |       26 |            0 |                    0 |
| base_14:isolation_forest               | r4.2-2     |      360 |            0 |                    0 |
| base_14:isolation_forest               | r4.2-3     |        2 |            0 |                    0 |
| base_14:kmeans_peer_group              | normal     |    90210 |            1 |                    0 |
| base_14:kmeans_peer_group              | r4.2-1     |       26 |            0 |                    0 |
| base_14:kmeans_peer_group              | r4.2-2     |      360 |            0 |                    0 |
| base_14:kmeans_peer_group              | r4.2-3     |        2 |            0 |                    1 |
| base_14:lstm_autoencoder               | normal     |    90210 |            1 |                    0 |
| base_14:lstm_autoencoder               | r4.2-1     |       26 |            0 |                    0 |
| base_14:lstm_autoencoder               | r4.2-2     |      360 |            0 |                    1 |
| base_14:lstm_autoencoder               | r4.2-3     |        2 |            0 |                    0 |
| base_plus_context_20:isolation_forest  | normal     |    90210 |            1 |                    0 |
| base_plus_context_20:isolation_forest  | r4.2-1     |       26 |            0 |                    0 |
| base_plus_context_20:isolation_forest  | r4.2-2     |      360 |            0 |                    0 |
| base_plus_context_20:isolation_forest  | r4.2-3     |        2 |            0 |                    0 |
| base_plus_context_20:kmeans_peer_group | normal     |    90210 |            1 |                    0 |
| base_plus_context_20:kmeans_peer_group | r4.2-1     |       26 |            0 |                    0 |
| base_plus_context_20:kmeans_peer_group | r4.2-2     |      360 |            0 |                    1 |
| base_plus_context_20:kmeans_peer_group | r4.2-3     |        2 |            0 |                    0 |
| base_plus_context_20:lstm_autoencoder  | normal     |    90210 |            1 |                    0 |
| base_plus_context_20:lstm_autoencoder  | r4.2-1     |       26 |            0 |                    0 |
| base_plus_context_20:lstm_autoencoder  | r4.2-2     |      360 |            0 |                    1 |
| base_plus_context_20:lstm_autoencoder  | r4.2-3     |        2 |            0 |                    0 |

Une valeur `NaN` de TTD signifie qu'aucune alerte n'a franchi le seuil pendant
la fenêtre observée. Une AUC-PR absente pour le scénario `normal` est attendue,
car cette catégorie ne contient aucun positif.

## Limites

- La prévalence est très faible : les performances absolues doivent être comparées
  à la baseline aléatoire et à la prévalence, pas interprétées comme une précision.
- Les labels CERT définissent des intervalles d'activité suspecte ; chaque journée
  de l'intervalle n'a pas nécessairement la même intensité ou la même certitude.
- Le dataset CERT est synthétique et une seule release, r4.2, est évaluée.
- Les modèles génèrent des alertes de priorisation, pas des décisions automatisées.
- Le benchmark contextuel et le walk-forward répondent à des protocoles différents
  et ne doivent pas être comparés sans le préciser.
- Les résultats par scénario reposent sur un nombre limité d'utilisateurs, en
  particulier pour certains scénarios.

## Conclusion du benchmark initial

Les modèles capturent un signal comportemental supérieur à la baseline aléatoire.
Le LSTM enrichi par les features contextuelles est le meilleur candidat dans le
benchmark holdout, tandis que le walk-forward montre un compromis différent entre
Isolation Forest, K-means et LSTM selon les fenêtres temporelles. Aucun modèle ne
justifie une décision automatique : l'usage recommandé est la priorisation d'un
volume limité d'alertes pour un analyste SOC. La suite logique est une validation
sur d'autres releases CERT ou sur des données réelles, avec un budget explicite
d'alertes quotidiennes et une mesure stable de Precision@K.
Ces résultats restent distincts du benchmark étendu à onze modèles produit par
`experiments.run_full_model_comparison`.
