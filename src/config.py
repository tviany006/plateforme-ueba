"""
Configuration centrale du projet.

Toutes les valeurs "en dur" (chemins, graines, hyperparamètres, seuils, bornes de
protocole) vivent ici, pour que src/, experiments/ et app/ pointent vers la même
source de vérité.

Référence scientifique : introduction générale et chapitre 1 du mémoire
(version v6). L'étude compare ONZE modèles (tableau 1), répartis en trois
paradigmes d'apprentissage (tableau 5) :

  - supervisé (7)        : régression logistique, Random Forest, XGBoost, SVM,
                           MLP, LSTM, GRU
  - non supervisé (2)    : Isolation Forest, Local Outlier Factor
  - semi-supervisé (2)   : One-Class SVM, auto-encodeur

Les modèles sont répartis en deux familles techniques (tableau 1) :
"ml_classique" (machines à noyau, ensembles d'arbres, distance) et
"deep_learning" (MLP, LSTM, GRU, auto-encodeur).
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# Chemins
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data" / "r4.2"
RESULTS_DIR = ROOT_DIR / "results"
CHECKPOINTS_DIR = ROOT_DIR / "models_checkpoints"
# Résultats de l'ancien protocole (benchmark initial à trois modèles, labels par
# intervalles, scores écrêtés). Conservés pour traçabilité, jamais mélangés aux
# résultats courants de RESULTS_DIR.
LEGACY_RESULTS_DIR = RESULTS_DIR / "legacy_avant_correction"

for _d in (RESULTS_DIR, CHECKPOINTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Reproductibilité
# ---------------------------------------------------------------------------
# Une différence n'est considérée comme établie que si elle se retrouve sur
# l'ensemble des répétitions (introduction v6, §3). Dix graines donnent une
# puissance suffisante au test de Wilcoxon signé apparié utilisé au chapitre 4.
SEED = 42
SEEDS: tuple[int, ...] = (42, 43, 44, 45, 46, 47, 48, 49, 50, 51)

# ---------------------------------------------------------------------------
# Fenêtre glissante (utilisée par LSTM, GRU et l'auto-encodeur)
# ---------------------------------------------------------------------------
WINDOW_SIZE = 10          # pas de temps (jours consécutifs dans une séquence)
N_FEATURES = 14           # nombre de variables comportementales de base
N_CONTEXT_FEATURES = 6    # variables contextuelles (nouveauté / écart au profil)
CALIBRATION_MAX_SAMPLES = 10_000

# ---------------------------------------------------------------------------
# Les onze modèles de l'étude comparative
# ---------------------------------------------------------------------------
MODEL_NAMES: tuple[str, ...] = (
    "logistic_regression",
    "random_forest",
    "xgboost",
    "svm",
    "isolation_forest",
    "one_class_svm",
    "lof",
    "mlp",
    "lstm",
    "gru",
    "autoencoder",
)

# Paradigme d'apprentissage : il détermine quelles observations sont utilisées à
# l'entraînement (cf. src/models/base.py).
MODEL_PARADIGM: dict[str, str] = {
    "logistic_regression": "supervised",
    "random_forest": "supervised",
    "xgboost": "supervised",
    "svm": "supervised",
    "mlp": "supervised",
    "lstm": "supervised",
    "gru": "supervised",
    "isolation_forest": "unsupervised",
    "lof": "unsupervised",
    "one_class_svm": "semi_supervised",
    "autoencoder": "semi_supervised",
}

# Famille technique : sert à la restitution par famille dans le mémoire
# (tableau 1) et dans l'application.
MODEL_FAMILY: dict[str, str] = {
    "logistic_regression": "ml_classique",
    "random_forest": "ml_classique",
    "xgboost": "ml_classique",
    "svm": "ml_classique",
    "isolation_forest": "ml_classique",
    "one_class_svm": "ml_classique",
    "lof": "ml_classique",
    "mlp": "deep_learning",
    "lstm": "deep_learning",
    "gru": "deep_learning",
    "autoencoder": "deep_learning",
}

# Libellés d'affichage (figures, tableaux, interface).
MODEL_DISPLAY_NAMES: dict[str, str] = {
    "logistic_regression": "Régression logistique",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "svm": "SVM (noyau gaussien)",
    "isolation_forest": "Isolation Forest",
    "one_class_svm": "One-Class SVM",
    "lof": "Local Outlier Factor",
    "mlp": "Perceptron multicouche",
    "lstm": "LSTM",
    "gru": "GRU",
    "autoencoder": "Auto-encodeur",
}

PARADIGM_DISPLAY_NAMES: dict[str, str] = {
    "supervised": "Supervisé",
    "unsupervised": "Non supervisé",
    "semi_supervised": "Semi-supervisé",
}

FAMILY_DISPLAY_NAMES: dict[str, str] = {
    "ml_classique": "Machine Learning classique",
    "deep_learning": "Deep Learning",
}

# Les modèles récurrents consomment une séquence de jours (fenêtre glissante) ;
# les autres modèles, y compris l'autoencodeur dense, consomment le vecteur jour.
SEQUENCE_MODELS: tuple[str, ...] = ("lstm", "gru")

# ---------------------------------------------------------------------------
# Hyperparamètres
# ---------------------------------------------------------------------------
MODEL_HYPERPARAMS: dict[str, dict] = {
    # --- supervisé, Machine Learning classique ---
    "logistic_regression": {
        "max_iter": 2000,
        "class_weight": "balanced",
        "random_state": SEED,
    },
    "random_forest": {
        "n_estimators": 300,
        "max_depth": None,
        "min_samples_leaf": 1,
        "class_weight": "balanced_subsample",
        # Échantillonnage stratifié reproductible pour borner le coût CPU/RAM.
        "max_train_samples": 50_000,
        "n_jobs": -1,
        "random_state": SEED,
    },
    "xgboost": {
        "n_estimators": 300,
        "max_depth": 4,
        "learning_rate": 0.1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        # Pas de pondération des positifs, choix fait sur la VALIDATION : avec la
        # configuration Optuna et 5 graines, l'absence de pondération donne la
        # meilleure AUC-PR de validation sur base (0,848), base_robust (0,326) et
        # ueba_robust (0,767), devant la racine du rapport et le rapport complet,
        # cf. results/class_weight_validation.md.
        # "auto" rétablit la pondération (src/models/classical_classifiers.py).
        "scale_pos_weight": 1.0,
        "tree_method": "hist",
        "eval_metric": "logloss",
        "n_jobs": -1,
        "random_state": SEED,
    },
    "svm": {
        "kernel": "rbf",
        "C": 1.0,
        "gamma": "scale",
        "class_weight": "balanced",
        # Le coût de SVC croît en O(n²) : l'entraînement est plafonné puis
        # échantillonné de façon stratifiée (cf. src/models/classical_classifiers.py).
        "max_train_samples": 5_000,
    },
    # --- non supervisé ---
    "isolation_forest": {
        "n_estimators": 200,
        "contamination": "auto",
        "n_jobs": -1,
        "random_state": SEED,
    },
    "lof": {
        "n_neighbors": 35,
        "contamination": "auto",
        "max_train_samples": 20_000,
    },
    # --- semi-supervisé ---
    "one_class_svm": {
        "kernel": "rbf",
        "gamma": "scale",
        # Part maximale d'observations normales que l'on accepte de laisser
        # hors de la frontière (Schölkopf et al., 2001, chapitre 1 §1.1-II-4).
        "nu": 0.05,
        "max_train_samples": 5_000,
    },
    # --- Deep Learning ---
    "mlp": {
        "hidden_sizes": (64, 32),
        "dropout": 0.2,
        "learning_rate": 1e-3,
        "weight_decay": 1e-4,
        "epochs": 30,
        "batch_size": 256,
        "patience": 5,
        "max_train_samples": 50_000,
        "device": "cpu",
    },
    "lstm": {
        "hidden_size": 32,
        "num_layers": 1,
        "dropout": 0.2,
        "learning_rate": 1e-3,
        "weight_decay": 1e-4,
        "epochs": 30,
        "batch_size": 128,
        "patience": 5,
        "max_train_samples": 50_000,
        "device": "cpu",
    },
    "gru": {
        "hidden_size": 32,
        "num_layers": 1,
        "dropout": 0.2,
        "learning_rate": 1e-3,
        "weight_decay": 1e-4,
        "epochs": 30,
        "batch_size": 128,
        "patience": 5,
        "max_train_samples": 50_000,
        "device": "cpu",
    },
    "autoencoder": {
        "hidden_size": 32,
        "latent_size": 8,
        "num_layers": 1,
        "learning_rate": 1e-3,
        "epochs": 15,
        "batch_size": 64,
        "device": "cpu",
    },
    # --- Modèles du benchmark historique (conception initiale) ---
    "kmeans_peer_group": {
        "n_clusters": 8,          # K (nombre de groupes de pairs)
        "random_state": SEED,
    },
    "lstm_autoencoder": {
        "hidden_size": 32,
        "latent_size": 8,
        "num_layers": 1,
        "learning_rate": 1e-3,
        "epochs": 15,
        "batch_size": 64,
        "device": "cpu",
    },
}

# ---------------------------------------------------------------------------
# Règle de décision commune
# ---------------------------------------------------------------------------
# Tous les modèles produisent un score : probabilité de la classe malveillante
# pour les modèles supervisés, score d'anomalie normalisé dans [0, 1] pour les
# autres. Le seuil est choisi sur la validation interne, jamais sur le test.
EVALUATION_THRESHOLDS: tuple[float, ...] = (
    0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95,
)
DEFAULT_THRESHOLD = 0.75
ENSEMBLE_WEIGHTS: dict[str, float] = {
    "isolation_forest": 0.40,
    "kmeans_peer_group": 0.30,
    "lstm_autoencoder": 0.30,
}
# Métrique optimisée lors de la sélection du seuil de validation.
THRESHOLD_SELECTION_METRIC = "f2"

# Comparaison "à taux de faux positifs contrôlé" (introduction v6, §2) : on
# mesure le rappel atteint lorsque l'on impose au modèle un budget de fausses
# alertes. Ce sont ces valeurs qui arbitrent HP et HS3.
FPR_TARGETS: tuple[float, ...] = (0.001, 0.01, 0.05, 0.10)

# ---------------------------------------------------------------------------
# Protocole d'évaluation
# ---------------------------------------------------------------------------
# Découpage chronologique unique : 55 % entraînement, 15 % validation, 30 % test,
# avec une zone tampon de 14 jours au début de la validation et du test, et chaque
# incident rattaché à la seule partition où il commence
# (cf. src.data.splits.chronological_split_with_buffer). Le 60/10/30 d'origine ne
# laissait que 6 initiés en validation une fois la zone tampon appliquée.
HOLDOUT_TRAIN_FRACTION = 0.55
HOLDOUT_VALIDATION_FRACTION = 0.15
HOLDOUT_BUFFER_DAYS = 14

# Validation temporelle glissante.
N_WALK_FORWARD_WINDOWS = 6
WALK_FORWARD_TRAIN_DAYS = 180
WALK_FORWARD_TEST_DAYS = 45
# Fraction terminale de chaque fenêtre d'entraînement réservée à la sélection
# du seuil et à l'arrêt précoce.
WALK_FORWARD_VALIDATION_FRACTION = 0.20

# Plafond d'observations d'entraînement pour les modèles séquentiels, afin que
# dix répétitions restent exécutables sur un poste de travail.
MAX_SEQUENCE_TRAIN_SAMPLES = 50_000

# ---------------------------------------------------------------------------
# Le jeu de données CERT r4.2
# ---------------------------------------------------------------------------
CERT_RELEASE = "4.2"
CERT_EVENT_SOURCES: tuple[str, ...] = ("logon", "device", "http", "email", "file")

# Les trois scénarios d'attaque du r4.2 (introduction v6, tableau 3). Les
# libellés reprennent les descriptions officielles de answers/scenarios.txt.
CERT_SCENARIOS: dict[int, dict[str, str]] = {
    1: {
        "id": "r4.2-1",
        "libelle": "Après-heures et fuite externe",
        "description": (
            "Un utilisateur qui ne se servait ni de support amovible ni en dehors "
            "des horaires se met à se connecter après les heures de bureau, à "
            "utiliser une clé USB et à téléverser des données vers wikileaks.org, "
            "puis quitte l'organisation."
        ),
    },
    2: {
        "id": "r4.2-2",
        "libelle": "Recherche d'emploi et vol USB",
        "description": (
            "Un utilisateur consulte des sites d'emploi et sollicite un concurrent. "
            "Avant de partir, il utilise une clé USB, à un rythme nettement "
            "supérieur à son activité antérieure, pour dérober des données."
        ),
    },
    3: {
        "id": "r4.2-3",
        "libelle": "Sabotage par enregistreur de frappe",
        "description": (
            "Un administrateur système mécontent télécharge un enregistreur de "
            "frappe et le transfère sur la machine de son supérieur, puis se "
            "connecte sous l'identité de celui-ci pour envoyer un courriel de "
            "masse alarmant. Il quitte immédiatement l'organisation."
        ),
    },
}

# Scénarios utilisés par le générateur synthétique de secours
# (src/data/synthetic.py) lorsque le corpus CERT officiel est absent.
SYNTHETIC_SCENARIOS: tuple[str, ...] = (
    "exfiltration_progressive",
    "vol_identifiants",
    "sabotage",
)
