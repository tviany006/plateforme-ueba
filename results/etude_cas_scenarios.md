# Étude de cas par scénario

Généré par `python -m experiments.run_etude_cas_scenarios`. Outil de l'approche (`models_checkpoints/approche_ueba/`, XGBoost moyenné sur 5 graines, jeu `ueba_robust`), test seul, niveau « élevée » = seuil de 1 % de faux positifs fixé sur la validation (rang ≥ 0.9860). Analyse descriptive : aucun réglage.

## Détection par scénario

|   scenario |   inities |   journees_malveillantes |   rappel_niveau_eleve |   inities_alertes |   rang_median |
|-----------:|----------:|-------------------------:|----------------------:|------------------:|--------------:|
|          1 |         7 |                       16 |                1      |                 7 |        0.9989 |
|          2 |         8 |                      221 |                0.9412 |                 8 |        0.9978 |
|          3 |         1 |                        2 |                1      |                 1 |        0.9976 |

## Part de chaque famille dans les contributions positives

| famille   |     1 |     2 |     3 |
|:----------|------:|------:|------:|
| base      | 0.039 | 0.073 | 0.111 |
| contenu   | 0.491 | 0.187 | 0.121 |
| horaires  | 0.139 | 0     | 0.105 |
| pairs     | 0.038 | 0.105 | 0.089 |
| profil    | 0.293 | 0.635 | 0.574 |

## Les 6 variables qui contribuent le plus, par scénario

`contribution_moyenne` : valeur de Shapley moyenne sur les journées malveillantes du scénario (échelle du score brut de XGBoost). `attendue` : la variable (ou son compteur de base) figure parmi les indicateurs déduits de la description du scénario.

### Scénario 1

Indicateurs attendus : connexions hors heures ouvrées, branchements USB, USB hors des horaires habituels, visites de sites de divulgation.

| variable                        | libelle                                                      | famille   |   contribution_moyenne |   valeur_malveillantes |   valeur_normales | attendue   |
|:--------------------------------|:-------------------------------------------------------------|:----------|-----------------------:|-----------------------:|------------------:|:-----------|
| n_http_leak                     | sites de divulgation                                         | contenu   |                  3.069 |                  0.75  |             0     | True       |
| n_device_disconnect_ratio_med   | retraits USB par rapport à sa médiane habituelle             | profil    |                  1.429 |                  1.188 |             0.13  | True       |
| n_http_leak_z30                 | sites de divulgation par rapport à ses 30 dernières journées | contenu   |                  1.279 |                  0.677 |            -0     | True       |
| n_device_outside_personal_hours | USB hors de ses horaires                                     | horaires  |                  0.65  |                  1.188 |             0.014 | True       |
| n_device_connect_ratio_med      | branchements USB par rapport à sa médiane habituelle         | profil    |                  0.459 |                  1.188 |             0.131 | True       |
| early_start_hours               | arrivée plus tôt que d'habitude                              | horaires  |                  0.41  |                  2.276 |             0.128 | True       |

### Scénario 2

Indicateurs attendus : visites de sites d'emploi, courriels externes (contact d'un concurrent), branchements USB et copies de fichiers sur clé.

| variable                      | libelle                                                           | famille   |   contribution_moyenne |   valeur_malveillantes |   valeur_normales | attendue   |
|:------------------------------|:------------------------------------------------------------------|:----------|-----------------------:|-----------------------:|------------------:|:-----------|
| n_device_disconnect_ratio_med | retraits USB par rapport à sa médiane habituelle                  | profil    |                  1.836 |                  1.003 |             0.13  | True       |
| n_email_ratio_med             | courriels par rapport à sa médiane habituelle                     | profil    |                  0.83  |                  0.88  |             0.787 | False      |
| n_http_job_search             | visites de sites d'emploi                                         | contenu   |                  0.681 |                  2.552 |             1.645 | True       |
| n_device_connect_ratio_med    | branchements USB par rapport à sa médiane habituelle              | profil    |                  0.649 |                  1.008 |             0.131 | True       |
| n_http_job_search_z30         | visites de sites d'emploi par rapport à ses 30 dernières journées | contenu   |                  0.401 |                  0.248 |             0.023 | True       |
| n_logon_peer_dev              | connexions par rapport à ses pairs                                | pairs     |                  0.359 |                  0.007 |             0.165 | False      |

### Scénario 3

Indicateurs attendus : fichier exécutable (enregistreur de frappe), connexion au poste d'un autre employé, courriel envoyé à tout le personnel.

| variable                      | libelle                                                           | famille   |   contribution_moyenne |   valeur_malveillantes |   valeur_normales | attendue   |
|:------------------------------|:------------------------------------------------------------------|:----------|-----------------------:|-----------------------:|------------------:|:-----------|
| n_email_ratio_med             | courriels par rapport à sa médiane habituelle                     | profil    |                  1.311 |                  0.958 |             0.787 | True       |
| n_device_disconnect_ratio_med | retraits USB par rapport à sa médiane habituelle                  | profil    |                  0.83  |                  1     |             0.13  | False      |
| n_device_connect_z30          | branchements USB par rapport à ses 30 dernières journées          | profil    |                  0.803 |                  0.976 |             0     | False      |
| n_http_job_search_z30         | visites de sites d'emploi par rapport à ses 30 dernières journées | contenu   |                  0.57  |                 -0.452 |             0.023 | False      |
| n_email_peer_dev              | courriels par rapport à ses pairs                                 | pairs     |                  0.559 |                  0.5   |            -0.203 | True       |
| n_logoff                      | déconnexions                                                      | base      |                  0.408 |                  5.5   |             1.137 | False      |

## Initié représentatif de chaque scénario

|   scenario | initie   |   journees_test |   journees_malveillantes |   malveillantes_alertees | premiere_malveillante   | premiere_alerte   |   jours_alerte_avant |   fausses_alertes_avant | journee_la_mieux_notee   |   score | variables                                                                                                                                                                                  |
|-----------:|:---------|----------------:|-------------------------:|-------------------------:|:------------------------|:------------------|---------------------:|------------------------:|:-------------------------|--------:|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
|          1 | JRG0207  |              32 |                        4 |                        4 | 2011-01-19              | 2011-01-19        |                    0 |                       0 | 2011-01-19               |  0.9987 | sites de divulgation = 1.00 ; retraits USB par rapport à sa médiane habituelle = 1.00 ; sites de divulgation par rapport à ses 30 dernières journées = 1.00                                |
|          2 | MDH0580  |              45 |                       29 |                       29 | 2011-01-04              | 2011-01-04        |                    0 |                       0 | 2011-02-17               |  0.9999 | retraits USB par rapport à sa médiane habituelle = 2.00 ; courriels par rapport à sa médiane habituelle = 1.00 ; visites de sites d'emploi par rapport à ses 30 dernières journées = -0.63 |
|          3 | JLM0364  |              84 |                        2 |                        2 | 2011-04-28              | 2011-04-28        |                    0 |                       0 | 2011-04-28               |  0.9988 | courriels par rapport à sa médiane habituelle = 1.00 ; retraits USB par rapport à sa médiane habituelle = 2.00 ; courriels par rapport à ses pairs = 1.00                                  |
