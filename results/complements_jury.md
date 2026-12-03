# Compléments aux relectures

Généré par `python -m experiments.run_complements_jury`. Jeu `ueba_robust`, configurations Optuna, 5 graines (42 à 46), seuils fixés sur la validation ; le test n'est que lu.

## 1. Charge de l'analyste (file de 5 par jour, test)

Écart de nouvelles enquêtes par jour (niveau journée − niveau employé), bootstrap par blocs de semaines (2 000 tirages).

|   enquetes_jour_niveau_journee |   enquetes_jour_niveau_employe |   ecart |   ic_bas |   ic_haut |   p |   jours |   semaines |
|-------------------------------:|-------------------------------:|--------:|---------:|----------:|----:|--------:|-----------:|
|                         1.6715 |                         1.1241 |  0.5474 |   0.3856 |    0.7299 |   0 |     137 |         20 |

## 2. Métriques de la littérature (test)

Part des initiés détectés quand on examine les b % de journées-utilisateur les mieux notées (budget d'investigation, Le et al. 2021) ; centile moyen des journées malveillantes dans le classement (plus il est bas, mieux c'est ; Tuor et al.).

| modele                  |   centile_moyen_journees_malv |   inities_budget_0.1pct |   inities_budget_0.5pct |   inities_budget_1pct |   inities_budget_5pct |
|:------------------------|------------------------------:|------------------------:|------------------------:|----------------------:|----------------------:|
| XGBoost (modèle retenu) |                        0.3549 |                  0.9375 |                  1      |                  1    |                 1     |
| Isolation Forest        |                       16.2248 |                  0      |                  0.1875 |                  0.25 |                 0.875 |

Détection au niveau des utilisateurs aux seuils de l'approche (Le et al. 2020) :

| seuil_tfp_journees   |   inities_detectes |   utilisateurs_normaux_alertes |
|:---------------------|-------------------:|-------------------------------:|
| 0,5 %                |                  1 |                         0.0733 |
| 1 %                  |                  1 |                         0.1019 |

## 3. Audit du signal USB

Variables USB : 9 (n_device_connect, n_device_disconnect, n_device_connect_z30, n_device_connect_ratio_med, n_device_disconnect_z30, n_device_disconnect_ratio_med, n_device_outside_personal_hours, n_device_connect_peer_dev, n_device_disconnect_peer_dev). Journées avec au moins un branchement USB : 15.6% des normales, 92.9% des malveillantes (test).

Règles simples (la variable seule sert de score) :

| regle                           |   auc_pr_validation |   auc_pr_test |
|:--------------------------------|--------------------:|--------------:|
| n_device_connect                |              0.0226 |        0.0147 |
| n_device_connect_ratio_med      |              0.064  |        0.0595 |
| n_device_disconnect_ratio_med   |              0.0644 |        0.0597 |
| n_device_connect_z30            |              0.0787 |        0.0692 |
| n_device_outside_personal_hours |              0.01   |        0.0055 |

XGBoost (5 graines) avec toutes les variables : AUC-PR test 0.7924 ; sans aucune variable USB : 0.7002 (validation : 0.7737 contre 0.6540).
Écart apparié (avec − sans) : 0.0921 [IC 95 % 0.0473 ; 0.1311], p = 0.0010.

## 4. Scénario jamais vu à l'entraînement

XGBoost appris sans aucune journée malveillante du scénario retiré (entraînement et validation), seuil de 1 % de faux positifs fixé sur cette validation ; évaluation sur les journées normales et celles du scénario retiré au test (hasard : 0.0002 pour le scénario 1, 0.0026 pour le 2).

|   scenario_retire | modele           |   positifs_scenario_train |   auc_pr_test_scenario |   rappel_tfp_1pct | inities_detectes   |
|------------------:|:-----------------|--------------------------:|-----------------------:|------------------:|:-------------------|
|                 1 | sans le scénario |                        46 |                 0.0009 |            0      | 0/7                |
|                 1 | modèle complet   |                        46 |                 0.7982 |            1      | 7/7                |
|                 1 | Isolation Forest |                        46 |                 0.0023 |          nan      | nan                |
|                 2 | sans le scénario |                       406 |                 0.0099 |            0      | 0/8                |
|                 2 | modèle complet   |                       406 |                 0.7761 |            0.9412 | 8/8                |
|                 2 | Isolation Forest |                       406 |                 0.0072 |          nan      | nan                |
