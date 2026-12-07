# Coût opérationnel de l'approche (journée réelle)

Généré par `python -m experiments.run_cout_operationnel` (médiane de 5 répétitions). Matériel : Intel64 Family 6 Model 142 Stepping 10, GenuineIntel, Windows 11, sans GPU.

| Étape | Mesure |
|---|---|
| Taille de l'approche enregistrée (5 modèles XGBoost) | 4.0 Mo |
| Chargement de l'approche | 8.53 s |
| Journée la plus chargée de la période de test | 2011-01-05 (889 employés actifs) |
| Notation et file d'alertes au niveau « élevée » | 140 ms (12 alertes) |
| Explication des alertes (3 variables chacune) | 73 ms |
| Classement des 5 employés à examiner (fenêtre de 21 jours, 11110 journées) | 266 ms |

Le calcul nocturne des variables à partir des journaux bruts n'est pas inclus.
