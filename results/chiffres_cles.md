# Chiffres clés du mémoire

Généré par `python -m experiments.build_key_figures` à partir des fichiers de `results/`. Chaque chiffre cité dans le mémoire doit provenir de cette fiche ou du fichier source indiqué.

## Données et découpage

| Chiffre | Valeur | Source |
|:--|:--|:--|
| Événements dans les journaux CERT r4.2 | 32 770 222 | `results/data_integrity_sources.parquet` |
| Taille des journaux (Go décimaux) | 16,2 Go | `results/data_integrity_sources.parquet` |
| Journées-utilisateur | 330 452 | `results/data_integrity.json` |
| Utilisateurs / jours | 1 000 / 501 | `results/data_integrity.json` |
| Journées malveillantes / initiés | 966 / 70 | `results/data_integrity.json` |
| Doublons et valeurs manquantes | 0 / 0 | `results/data_integrity.json` |
| Entraînement : période, journées, positifs, initiés | 02/01/2010 → 03/10/2010 · 190 289 · 464 · 36 | `results/split_summary.parquet` |
| Validation : période, journées, positifs, initiés | 18/10/2010 → 17/12/2010 · 40 067 · 186 · 16 | `results/split_summary.parquet` |
| Test : période, journées, positifs, initiés | 01/01/2011 → 17/05/2011 · 84 014 · 239 · 16 | `results/split_summary.parquet` |
| Prévalence du test | 0,0028 | `results/split_summary.parquet` |

## Artefact du volume web

| Chiffre | Valeur | Source |
|:--|:--|:--|
| Volume web modifié · journées normales (test) | 0,44 % | `results/web_volume_stability.parquet` |
| Volume web modifié · journées malveillantes (test) | 70,3 % | `results/web_volume_stability.parquet` |
| AUC-PR de la règle « le volume a changé » [IC 95 %] | 0,220 [0,104–0,310] | `results/web_volume_rules.parquet` |
| Part SHAP du volume web pour XGBoost (base, positifs) | 42,7 % | `results/web_volume_shap.parquet` |
| Part SHAP du volume web pour XGBoost (ueba_full, positifs) | 62,1 % | `results/web_volume_shap.parquet` |

## Onze modèles, 10 graines, configurations Optuna (AUC-PR test, moyenne ± écart-type)

| Chiffre | Valeur | Source |
|:--|:--|:--|
| base · xgboost | 0,850 ± 0,003 (rappel à TFP 1 % 0,939) | `results/seed_stability_base.parquet` |
| base · random_forest | 0,722 ± 0,006 (rappel à TFP 1 % 0,865) | `results/seed_stability_base.parquet` |
| base · lstm | 0,339 ± 0,088 (rappel à TFP 1 % 0,697) | `results/seed_stability_base.parquet` |
| base · gru | 0,245 ± 0,089 (rappel à TFP 1 % 0,633) | `results/seed_stability_base.parquet` |
| base · mlp | 0,114 ± 0,013 (rappel à TFP 1 % 0,416) | `results/seed_stability_base.parquet` |
| base · svm | 0,049 ± 0,000 (rappel à TFP 1 % 0,297) | `results/seed_stability_base.parquet` |
| base · logistic_regression | 0,021 ± 0,000 (rappel à TFP 1 % 0,004) | `results/seed_stability_base.parquet` |
| base · lof | 0,012 ± 0,000 (rappel à TFP 1 % 0,050) | `results/seed_stability_base.parquet` |
| base · autoencoder | 0,012 ± 0,002 (rappel à TFP 1 % 0,041) | `results/seed_stability_base.parquet` |
| base · one_class_svm | 0,012 ± 0,000 (rappel à TFP 1 % 0,054) | `results/seed_stability_base.parquet` |
| base · isolation_forest | 0,009 ± 0,000 (rappel à TFP 1 % 0,006) | `results/seed_stability_base.parquet` |
| base_robust · xgboost | 0,320 ± 0,005 (rappel à TFP 1 % 0,614) | `results/seed_stability_base_robust.parquet` |
| base_robust · gru | 0,265 ± 0,068 (rappel à TFP 1 % 0,649) | `results/seed_stability_base_robust.parquet` |
| base_robust · lstm | 0,229 ± 0,087 (rappel à TFP 1 % 0,631) | `results/seed_stability_base_robust.parquet` |
| base_robust · random_forest | 0,181 ± 0,007 (rappel à TFP 1 % 0,452) | `results/seed_stability_base_robust.parquet` |
| base_robust · mlp | 0,117 ± 0,016 (rappel à TFP 1 % 0,414) | `results/seed_stability_base_robust.parquet` |
| base_robust · svm | 0,062 ± 0,000 (rappel à TFP 1 % 0,251) | `results/seed_stability_base_robust.parquet` |
| base_robust · logistic_regression | 0,021 ± 0,000 (rappel à TFP 1 % 0,004) | `results/seed_stability_base_robust.parquet` |
| base_robust · lof | 0,012 ± 0,000 (rappel à TFP 1 % 0,059) | `results/seed_stability_base_robust.parquet` |
| base_robust · one_class_svm | 0,011 ± 0,000 (rappel à TFP 1 % 0,059) | `results/seed_stability_base_robust.parquet` |
| base_robust · autoencoder | 0,010 ± 0,002 (rappel à TFP 1 % 0,034) | `results/seed_stability_base_robust.parquet` |
| base_robust · isolation_forest | 0,009 ± 0,000 (rappel à TFP 1 % 0,008) | `results/seed_stability_base_robust.parquet` |
| ueba_robust · xgboost | 0,786 ± 0,007 (rappel à TFP 1 % 0,944) | `results/seed_stability_ueba_robust.parquet` |
| ueba_robust · random_forest | 0,638 ± 0,005 (rappel à TFP 1 % 0,865) | `results/seed_stability_ueba_robust.parquet` |
| ueba_robust · lstm | 0,591 ± 0,088 (rappel à TFP 1 % 0,879) | `results/seed_stability_ueba_robust.parquet` |
| ueba_robust · gru | 0,517 ± 0,059 (rappel à TFP 1 % 0,910) | `results/seed_stability_ueba_robust.parquet` |
| ueba_robust · mlp | 0,385 ± 0,092 (rappel à TFP 1 % 0,734) | `results/seed_stability_ueba_robust.parquet` |
| ueba_robust · svm | 0,302 ± 0,000 (rappel à TFP 1 % 0,515) | `results/seed_stability_ueba_robust.parquet` |
| ueba_robust · logistic_regression | 0,291 ± 0,000 (rappel à TFP 1 % 0,577) | `results/seed_stability_ueba_robust.parquet` |
| ueba_robust · lof | 0,074 ± 0,000 (rappel à TFP 1 % 0,134) | `results/seed_stability_ueba_robust.parquet` |
| ueba_robust · autoencoder | 0,073 ± 0,003 (rappel à TFP 1 % 0,107) | `results/seed_stability_ueba_robust.parquet` |
| ueba_robust · one_class_svm | 0,057 ± 0,000 (rappel à TFP 1 % 0,113) | `results/seed_stability_ueba_robust.parquet` |
| ueba_robust · isolation_forest | 0,011 ± 0,001 (rappel à TFP 1 % 0,037) | `results/seed_stability_ueba_robust.parquet` |

## Réglage Optuna (AUC-PR de validation, défaut → meilleur)

| Chiffre | Valeur | Source |
|:--|:--|:--|
| base · xgboost | 0,843 → 0,851 | `results/hyperparam_search_base.json` |
| base · random_forest | 0,542 → 0,689 | `results/hyperparam_search_base.json` |
| base · lstm | 0,146 → 0,258 | `results/hyperparam_search_base.json` |
| base · gru | 0,131 → 0,147 | `results/hyperparam_search_base.json` |
| base_robust · xgboost | 0,319 → 0,338 | `results/hyperparam_search_base_robust.json` |
| base_robust · random_forest | 0,204 → 0,250 | `results/hyperparam_search_base_robust.json` |
| base_robust · lstm | 0,146 → 0,174 | `results/hyperparam_search_base_robust.json` |
| base_robust · gru | 0,117 → 0,143 | `results/hyperparam_search_base_robust.json` |
| ueba_robust · xgboost | 0,749 → 0,781 | `results/hyperparam_search_ueba_robust.json` |
| ueba_robust · random_forest | 0,520 → 0,705 | `results/hyperparam_search_ueba_robust.json` |
| ueba_robust · lstm | 0,335 → 0,663 | `results/hyperparam_search_ueba_robust.json` |
| ueba_robust · gru | 0,374 → 0,548 | `results/hyperparam_search_ueba_robust.json` |

## Déséquilibre des classes (XGBoost, 10 graines)

| Chiffre | Valeur | Source |
|:--|:--|:--|
| Stratégie « aucune » | 0,857 ± 0,005 | `results/imbalance_ablation_summary.parquet` |
| Stratégie « ponderation » | 0,834 ± 0,006 | `results/imbalance_ablation_summary.parquet` |
| Stratégie « sous_echantillonnage » | 0,743 ± 0,037 | `results/imbalance_ablation_summary.parquet` |
| Stratégie « smote » | 0,843 ± 0,006 | `results/imbalance_ablation_summary.parquet` |
| Stratégie « poids_par_initie » | 0,814 ± 0,009 | `results/imbalance_ablation_summary.parquet` |

## Modèle final (ensemble pondéré choisi sur la validation, ueba_robust)

| Chiffre | Valeur | Source |
|:--|:--|:--|
| AUC-PR modèle final [IC 95 %] | 0,793 [0,638–0,901] | `results/tuned_paired_ensemble_metrics.parquet, final_model_ci_ueba_robust.parquet` |
| AUC-PR xgboost [IC 95 %] | 0,793 [0,638–0,901] | `results/tuned_paired_ensemble_metrics.parquet, final_model_ci_ueba_robust.parquet` |
| AUC-PR lstm [IC 95 %] | 0,679 [0,476–0,843] | `results/tuned_paired_ensemble_metrics.parquet, final_model_ci_ueba_robust.parquet` |
| AUC-PR gru [IC 95 %] | 0,642 [0,449–0,787] | `results/tuned_paired_ensemble_metrics.parquet, final_model_ci_ueba_robust.parquet` |
| Rappel à TFP 1 % [IC 95 %] | 0,954 [0,852–1,000] | `results/final_model_ci_ueba_robust.parquet` |
| Poids (xgboost, lstm, gru) choisis sur la validation | (1.0, 0.0, 0.0) | `results/tuned_paired_ensemble_metrics.parquet` |
| AUC-PR validation / test du modèle final | 0,772 / 0,793 | `results/tuned_paired_ensemble_metrics.parquet` |
| A posteriori : XGBoost + LSTM (moyenne simple, retenue un temps d'après le test) | validation 0,658 · test 0,812 | `results/tuned_paired_ensemble_metrics.parquet` |
| Terrain · seuil TFP 1 % (validation) | 8,6 alertes/jour · précision 0,194 · rappel 0,954 · 16/16 initiés · délai médian depuis le premier acte réel 0 j (max 7) · 8 initiés alertés avant leur premier acte | `results/final_model_field_ueba_robust.parquet` |
| Terrain · budget 5 alertes / jour | 5,0 alertes/jour · précision 0,289 · rappel 0,828 · 16/16 initiés · délai médian depuis le premier acte réel 0 j (max 7) · 6 initiés alertés avant leur premier acte | `results/final_model_field_ueba_robust.parquet` |
| Terrain · budget 10 alertes / jour | 10,0 alertes/jour · précision 0,161 · rappel 0,921 · 16/16 initiés · délai médian depuis le premier acte réel 0 j (max 7) · 8 initiés alertés avant leur premier acte | `results/final_model_field_ueba_robust.parquet` |
| Terrain · budget 20 alertes / jour | 19,9 alertes/jour · précision 0,085 · rappel 0,971 · 16/16 initiés · délai médian depuis le premier acte réel 0 j (max 7) · 10 initiés alertés avant leur premier acte | `results/final_model_field_ueba_robust.parquet` |
| AUC-ROC du modèle final (test) | 0,9979 | `results/final_model_scores_ueba_robust.parquet` |
| Compromis à TFP 0,1 % | 2,5 alertes/jour · précision 0,547 · rappel 0,778 · 16/16 initiés | `results/final_model_tradeoff.parquet` |
| Scénario 1 (journées, initiés) | AUC-PR 0,799 (16 j, 7 initiés) | `results/final_model_scenarios_ueba_robust.parquet` |
| Scénario 2 (journées, initiés) | AUC-PR 0,777 (221 j, 8 initiés) | `results/final_model_scenarios_ueba_robust.parquet` |
| Scénario 3 (journées, initiés) | AUC-PR 0,264 (2 j, 1 initié) — non interprétable | `results/final_model_scenarios_ueba_robust.parquet` |

## Contrôles de robustesse du modèle final

| Chiffre | Valeur | Source |
|:--|:--|:--|
| Pondération XGBoost choisie sur la validation · base | aucune (1) (AUC-PR validation 0,848) | `results/class_weight_validation.parquet` |
| Pondération XGBoost choisie sur la validation · base_robust | aucune (1) (AUC-PR validation 0,326) | `results/class_weight_validation.parquet` |
| Pondération XGBoost choisie sur la validation · ueba_robust | aucune (1) (AUC-PR validation 0,767) | `results/class_weight_validation.parquet` |
| Rangs par rapport à la validation (TFP 1 %) | TFP test 0,0100 · rappel 0,946 · précision 0,213 · 7,8 alertes/jour | `results/robustness_rangs.parquet` |
| Sans les variables de contenu liées aux scénarios | AUC-PR validation 0,683 · test 0,711 (écart -0,081, IC 95 % -0,109 ; -0,053) | `results/robustness_ablation_contenu.parquet` |
| AUC-PR hors scénario 2 | 0,773 (18 j, 8 initiés) | `results/robustness_hors_scenario_2.parquet` |
| Holm sur une seule famille (significatifs) | 24 sur 36 (par fichier : 24) | `results/robustness_holm_global.parquet` |

## Tests appariés après correction de Holm

| Chiffre | Valeur | Source |
|:--|:--|:--|
| paired_tests : significatifs (IC 95 % → Holm) | 18 → 17 sur 22 | `results/paired_tests.parquet` |
| tuned_paired_ensemble_tests : significatifs (IC 95 % → Holm) | 8 → 7 sur 14 | `results/tuned_paired_ensemble_tests.parquet` |
| base_robust · xgboost − gru | -0,011 [-0,158 ; 0,124], p Holm 1,000 (non significatif) | `results/tuned_paired_ensemble_tests.parquet` |
| base_robust · xgboost − lstm | -0,099 [-0,224 ; 0,014], p Holm 0,546 (non significatif) | `results/tuned_paired_ensemble_tests.parquet` |
| base_robust · xgboost + gru − xgboost | 0,208 [0,126 ; 0,321], p Holm 0,007 (significatif) | `results/tuned_paired_ensemble_tests.parquet` |
| base_robust · xgboost + gru − gru | 0,197 [0,088 ; 0,318], p Holm 0,007 (significatif) | `results/tuned_paired_ensemble_tests.parquet` |
| base_robust · xgboost + lstm − xgboost | 0,251 [0,178 ; 0,334], p Holm 0,007 (significatif) | `results/tuned_paired_ensemble_tests.parquet` |
| base_robust · ensemble pondéré − xgboost | 0,184 [0,125 ; 0,252], p Holm 0,007 (significatif) | `results/tuned_paired_ensemble_tests.parquet` |
| base_robust · ensemble pondéré − xgboost + lstm | -0,067 [-0,114 ; -0,031], p Holm 0,007 (significatif) | `results/tuned_paired_ensemble_tests.parquet` |
| ueba_robust · xgboost − gru | 0,151 [0,059 ; 0,261], p Holm 0,007 (significatif) | `results/tuned_paired_ensemble_tests.parquet` |
| ueba_robust · xgboost − lstm | 0,114 [0,006 ; 0,223], p Holm 0,252 (non significatif) | `results/tuned_paired_ensemble_tests.parquet` |
| ueba_robust · xgboost + gru − xgboost | 0,028 [-0,004 ; 0,079], p Holm 0,546 (non significatif) | `results/tuned_paired_ensemble_tests.parquet` |
| ueba_robust · xgboost + gru − gru | 0,179 [0,105 ; 0,286], p Holm 0,007 (significatif) | `results/tuned_paired_ensemble_tests.parquet` |
| ueba_robust · xgboost + lstm − xgboost | 0,019 [-0,031 ; 0,084], p Holm 1,000 (non significatif) | `results/tuned_paired_ensemble_tests.parquet` |
| ueba_robust · ensemble pondéré − xgboost | 0,000 [0,000 ; 0,000], p Holm 1,000 (non significatif) | `results/tuned_paired_ensemble_tests.parquet` |
| ueba_robust · ensemble pondéré − xgboost + lstm | -0,019 [-0,084 ; 0,031], p Holm 1,000 (non significatif) | `results/tuned_paired_ensemble_tests.parquet` |

## Robustesse temporelle (5 plis)

| Chiffre | Valeur | Source |
|:--|:--|:--|
| AUC-PR moyenne · gru | 0,475 ± 0,297 | `results/final_walk_forward_ueba_robust.parquet` |
| AUC-PR moyenne · lstm | 0,493 ± 0,340 | `results/final_walk_forward_ueba_robust.parquet` |
| AUC-PR moyenne · modèle final | 0,695 ± 0,324 | `results/final_walk_forward_ueba_robust.parquet` |
| AUC-PR moyenne · xgboost | 0,587 ± 0,265 | `results/final_walk_forward_ueba_robust.parquet` |
| AUC-PR moyenne plis interprétables (1, 2, 3, 4) · gru | 0,516 | `results/final_walk_forward_ueba_robust.parquet` |
| AUC-PR moyenne plis interprétables (1, 2, 3, 4) · lstm | 0,535 | `results/final_walk_forward_ueba_robust.parquet` |
| AUC-PR moyenne plis interprétables (1, 2, 3, 4) · modèle final | 0,618 | `results/final_walk_forward_ueba_robust.parquet` |
| AUC-PR moyenne plis interprétables (1, 2, 3, 4) · xgboost | 0,591 | `results/final_walk_forward_ueba_robust.parquet` |

## Sensibilité à la fenêtre et compléments

| Chiffre | Valeur | Source |
|:--|:--|:--|
| Fenêtre 5 j · AUC-PR validation LSTM / GRU | 0,596 / 0,494 | `results/hyperparam_search_ueba_robust_w5.json` |
| Fenêtre 20 j · AUC-PR validation LSTM / GRU | 0,696 / 0,532 | `results/hyperparam_search_ueba_robust_w20.json` |
| Fenêtre 20 j · ensemble pondéré (poids, validation, test) | (0.9, 0.1, -0.0) · 0,786 · 0,842 | `results/tuned_paired_ensemble_metrics_w20.parquet` |
| Fenêtre 20 j · ensemble pondéré − XGBoost | 0,049 [0,028 ; 0,087], p Holm 0,003 | `results/tuned_paired_ensemble_tests_w20.parquet` |
| Rappel à TFP 1 % (5 graines) · LSTM / GRU / XGBoost | 0,967 / 0,971 / 0,954 | `results/tuned_paired_ensemble_metrics.parquet` |
| Compromis à TFP 0,5 % | 5,4 alertes/jour · précision 0,296 · rappel 0,912 | `results/final_model_tradeoff.parquet` |
| Journées-utilisateur actives par jour au test (moyenne) | 613 | `results/final_model_scores_ueba_robust.parquet` |

## Analyses complémentaires

| Chiffre | Valeur | Source |
|:--|:--|:--|
| Temps · xgboost | entraînement 8,6 s · score de 888 utilisateurs 6,1 ms (une graine) | `results/final_model_timings_ueba_robust.parquet` |
| Temps · lstm | entraînement 52,8 s · score de 888 utilisateurs 16,6 ms (une graine) | `results/final_model_timings_ueba_robust.parquet` |
| Temps · gru | entraînement 134,9 s · score de 888 utilisateurs 22,3 ms (une graine) | `results/final_model_timings_ueba_robust.parquet` |
| Initiés alertés avant leur première journée malveillante | 8 / 16 | `results/final_model_pre_attack_ueba_robust.parquet` |
| XGBoost selon le nombre d'initiés connus (AUC-PR validation) | 2 : 0,120 · 5 : 0,263 · 10 : 0,528 · 20 : 0,663 · 36 : 0,781 | `results/final_model_label_scarcity_ueba_robust.parquet` |
| XGBoost avec 5 initiés connus (test, moyenne ± écart-type ; journées positives) | 0,264 ± 0,162 ; 56 j | `results/final_model_label_scarcity_ueba_robust.parquet` |
| Meilleur détecteur non supervisé ou semi-supervisé (AUC-PR validation) | autoencoder 0,132 | `results/hyperparam_search_ueba_robust.json` |
| SHAP XGBoost (ueba_robust) · 4 premières variables | n_device_disconnect_ratio_med 15,5 % · n_http_job_search 7,7 % · n_email_ratio_med 6,5 % · n_device_connect_ratio_med 6,0 % | `results/shap_best_ueba_robust.parquet` |

## Approche proposée et verdicts des hypothèses (recadrage du 02/11/2026)

| Chiffre | Valeur | Source |
|:--|:--|:--|
| Outil · seuils de priorité (fixés sur la validation) | critique 0,1 % de FP : score ≥ 0,9960 · élevée 1,0 % de FP : score ≥ 0,9860 · à surveiller 5,0 % de FP : score ≥ 0,9457 | `results/approche_ueba.json` |
| Outil · contrôle (lecture seule) | AUC-PR validation 0,774 · test 0,791 · niveau « élevée » : TFP test 1,00 %, rappel 0,946 | `results/approche_ueba.json` |
| File d'alertes de démonstration (14/02/2011, niveau « élevée » ou plus) | 874 employés actifs · 12 alertes · 3 journées malveillantes d'après CERT | `results/alertes/alertes_2011-02-14.csv` |
| HP · analyse comportementale fiable | confirmée avec réserves : AUC-PR 0,793 [0,638 ; 0,901], 279 fois le hasard, 16/16 initiés | `results/final_model_ci_ueba_robust.parquet, final_model_field_ueba_robust.parquet` |
| HS1 · indicateurs comportementaux > compteurs bruts | confirmée avec réserves : XGBoost 0,320 → 0,786 (10 graines), écart apparié 0,460 [0,352 ; 0,586] | `results/seed_stability_*.parquet, paired_tests.parquet` |
| HS2 · Deep Learning séquentiel > modèles classiques | non confirmée (aucun réseau significativement meilleur) : XGBoost / LSTM / GRU base 0,850 / 0,339 / 0,245 · base_robust 0,320 / 0,229 / 0,265 · ueba_robust 0,786 / 0,591 / 0,517 | `results/seed_stability_*.parquet, tuned_paired_ensemble_tests.parquet` |
| HS3 · exploitable par un SOC | confirmée avec réserves : 2,5 à 8,6 alertes/jour (TFP 0,1 % à 1 %), délai médian 0 j depuis le premier acte réel, explication SHAP de chaque alerte ; réserves : précision 0,194 et pic de 19 alertes/jour au niveau 1 %, 33,3 alertes/jour au niveau 5 % | `results/final_model_tradeoff.parquet, final_model_field_ueba_robust.parquet` |
| Validation glissante · modèle final, plis interprétables (1 à 4) | moyenne 0,618 · de 0,168 à 0,905 | `results/final_walk_forward_ueba_robust.parquet` |
