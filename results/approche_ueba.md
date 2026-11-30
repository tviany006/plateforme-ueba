# Approche proposée : modèle enregistré

Généré par `python -m experiments.entrainer_approche`. Jeu `ueba_robust`, XGBoost (configuration Optuna) moyenné sur 5 graines, entraîné sur la seule partition d'entraînement. Le score est le rang centile par rapport aux scores de validation ; les seuils sont fixés sur la validation. Le test n'est lu qu'à titre de contrôle.

Modèles enregistrés dans `models_checkpoints/approche_ueba/`.

## Seuils de priorité (fixés sur la validation)

| Niveau | Taux de faux positifs visé | Seuil de score |
|---|---|---|
| critique | 0.1% | 0.9960 |
| élevée | 1.0% | 0.9860 |
| à surveiller | 5.0% | 0.9457 |

## Contrôle (lecture seule)

- AUC-PR de validation : 0.7737
- AUC-PR du test : 0.7907
- Au seuil « élevée » (1 % visé) : taux de faux positifs au test 0.0100, rappel 0.9456
