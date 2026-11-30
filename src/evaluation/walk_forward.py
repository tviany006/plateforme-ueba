"""
ANCIEN PROTOCOLE — module conservé pour traçabilité, utilisé seulement par les scripts
archivés (experiments/run_training.py, run_walk_forward.py, …) et par le benchmark
historique. N'intervient dans aucun résultat actuel du mémoire.

Boucle walk-forward complète (chapitre 3, section 3.4) : pour chaque fenêtre
temporelle successive, on entraîne chaque modèle sur la période d'entraînement
et on l'évalue sur la période de test qui suit immédiatement, sans jamais
réutiliser d'information future. C'est ce protocole, plus exigeant qu'un split
80/20 unique, qui met à l'épreuve l'hypothèse H2 du mémoire.
"""
from __future__ import annotations

import pandas as pd
import numpy as np

from src.config import ENSEMBLE_WEIGHTS, EVALUATION_THRESHOLDS, MODEL_HYPERPARAMS
from src.data.features import FEATURE_NAMES, build_daily_features, build_windows
from src.data.splits import generate_walk_forward_windows, split_by_window
from src.evaluation.metrics import compute_all_metrics
from src.evaluation.baselines import fit_baselines, score_baselines
from src.models.isolation_forest import IsolationForestModel
from src.models.kmeans_peer_group import KMeansPeerGroupModel
from src.models.lstm_autoencoder import LSTMAutoencoderModel

MODEL_REGISTRY = {
    "isolation_forest": IsolationForestModel,
    "kmeans_peer_group": KMeansPeerGroupModel,
    "lstm_autoencoder": LSTMAutoencoderModel,
}


def _fresh_model(name: str):
    params = dict(MODEL_HYPERPARAMS[name])
    if name == "lstm_autoencoder":
        # Le walk-forward répète l'entraînement sur six fenêtres. Cette borne
        # garde le protocole reproductible sans changer l'entraînement final.
        params["epochs"] = min(params.get("epochs", 15), 5)
        params["batch_size"] = max(params.get("batch_size", 64), 128)
    return MODEL_REGISTRY[name](**params)


def _select_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    candidates = []
    for candidate in EVALUATION_THRESHOLDS:
        metrics = compute_all_metrics(y_true, scores, candidate)
        candidates.append((float(metrics["f2"]), candidate))
    return max(candidates, key=lambda item: item[0])[1]


def run_walk_forward(threshold: float = 0.75) -> pd.DataFrame:
    """Exécute le walk-forward pour les 3 modèles et retourne une table longue :
    une ligne par (modèle, fenêtre, métrique)."""
    feats = build_daily_features()
    windows = generate_walk_forward_windows(feats["date"])

    rows = []
    for window in windows:
        train_daily, test_daily = split_by_window(feats, window)
        if train_daily.empty or test_daily.empty:
            continue

        validation_cut = train_daily["date"].quantile(0.80)
        fit_daily = train_daily[train_daily["date"] < validation_cut]
        validation_daily = train_daily[train_daily["date"] >= validation_cut]
        X_train_daily = fit_daily[FEATURE_NAMES].to_numpy(dtype=np.float32)
        X_validation_daily = validation_daily[FEATURE_NAMES].to_numpy(dtype=np.float32)
        X_test_daily = test_daily[FEATURE_NAMES].to_numpy()
        y_test_daily = test_daily["label"].to_numpy()

        baseline_scores = score_baselines(
            test_daily,
            fit_baselines(fit_daily),
        )
        for name, scores in baseline_scores.items():
            validation_baseline = score_baselines(validation_daily, fit_baselines(fit_daily))[name]
            selected_threshold = _select_threshold(validation_daily["label"].to_numpy(), validation_baseline)
            metrics = compute_all_metrics(y_test_daily, scores, selected_threshold)
            rows.append(_row(name, window, metrics, y_test_daily, scores))
            rows[-1]["selected_threshold"] = selected_threshold

        daily_scores: dict[str, np.ndarray] = {}
        validation_daily_scores: dict[str, np.ndarray] = {}
        for name in ("isolation_forest", "kmeans_peer_group"):
            model = _fresh_model(name).fit(X_train_daily)
            model.fit_score_calibration(X_train_daily)
            validation_scores = model.score(X_validation_daily)
            selected_threshold = _select_threshold(validation_daily["label"].to_numpy(), validation_scores)
            validation_daily_scores[name] = validation_scores
            scores = model.score(X_test_daily)
            daily_scores[name] = scores
            metrics = compute_all_metrics(y_test_daily, scores, selected_threshold)
            rows.append(_row(name, window, metrics, y_test_daily, scores))
            rows[-1]["selected_threshold"] = selected_threshold

        # Le LSTM-AE a besoin de fenêtres glissantes ; on les construit à partir
        # de l'historique complet (cf. docstring de build_windows), puis on les
        # filtre sur les mêmes bornes train/test que les 2 autres modèles.
        fit_windows = build_windows(feats, date_range=(window.train_start, validation_cut))
        validation_windows = build_windows(feats, date_range=(validation_cut, window.train_end))
        test_windows = build_windows(feats, date_range=(window.test_start, window.test_end))
        if len(fit_windows["X"]) == 0 or len(validation_windows["X"]) == 0 or len(test_windows["X"]) == 0:
            continue
        fit_X = fit_windows["X"]
        if len(fit_X) > 50000:
            rng = np.random.default_rng(42 + window.window_id)
            fit_X = fit_X[rng.choice(len(fit_X), 50000, replace=False)]
        lstm = _fresh_model("lstm_autoencoder").fit(fit_X)
        lstm.fit_score_calibration(fit_X)
        validation_lstm_scores = lstm.score(validation_windows["X"])
        selected_threshold = _select_threshold(validation_windows["y"], validation_lstm_scores)
        lstm_scores = lstm.score(test_windows["X"])
        metrics = compute_all_metrics(test_windows["y"], lstm_scores, selected_threshold)
        rows.append(_row("lstm_autoencoder", window, metrics, test_windows["y"], lstm_scores))
        rows[-1]["selected_threshold"] = selected_threshold

        # Les scores sont fusionnés uniquement sur les couples (utilisateur, date)
        # présents dans les trois évaluations, afin d'éviter un alignement implicite.
        daily_frame = test_daily[["user", "date", "label"]].copy()
        for name, scores in daily_scores.items():
            daily_frame[name] = scores
        lstm_frame = pd.DataFrame(
            {
                "user": test_windows["user"],
                "date": pd.to_datetime(test_windows["date"]),
                "lstm_autoencoder": lstm_scores,
            }
        )
        validation_frame = validation_daily[["user", "date", "label"]].copy()
        for name, scores in validation_daily_scores.items():
            validation_frame[name] = scores
        validation_lstm_frame = pd.DataFrame(
            {
                "user": validation_windows["user"],
                "date": pd.to_datetime(validation_windows["date"]),
                "lstm_autoencoder": validation_lstm_scores,
            }
        )
        validation_aligned = validation_frame.merge(
            validation_lstm_frame, on=["user", "date"], how="inner"
        )
        aligned = daily_frame.merge(lstm_frame, on=["user", "date"], how="inner")
        if not aligned.empty and not validation_aligned.empty:
            ensemble_scores = sum(
                weight * aligned[name].to_numpy()
                for name, weight in ENSEMBLE_WEIGHTS.items()
            )
            ensemble_labels = aligned["label"].to_numpy()
            validation_ensemble_scores = sum(
                weight * validation_aligned[name].to_numpy()
                for name, weight in ENSEMBLE_WEIGHTS.items()
            )
            ensemble_threshold = _select_threshold(
                validation_aligned["label"].to_numpy(), validation_ensemble_scores
            )
            ensemble_metrics = compute_all_metrics(
                ensemble_labels,
                ensemble_scores,
                ensemble_threshold,
            )
            rows.append(
                _row(
                    "ensemble",
                    window,
                    ensemble_metrics,
                    ensemble_labels,
                    ensemble_scores,
                )
            )
            rows[-1]["selected_threshold"] = ensemble_threshold

    return pd.DataFrame(rows)


def _row(
    model_name: str,
    window,
    metrics: dict,
    y_true,
    scores,
) -> dict:
    threshold_metrics = {}
    for candidate in EVALUATION_THRESHOLDS:
        candidate_metrics = compute_all_metrics(y_true, scores, candidate)
        for metric_name in ("precision", "recall", "f1", "f2"):
            threshold_metrics[f"threshold_{candidate:g}_{metric_name}"] = candidate_metrics[metric_name]
    return {
        "model": model_name,
        "window_id": window.window_id,
        "train_start": window.train_start,
        "train_end": window.train_end,
        "test_start": window.test_start,
        "test_end": window.test_end,
        **metrics,
        **threshold_metrics,
    }
