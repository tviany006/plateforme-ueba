"""Protocole expérimental partagé (CLAUDE.md, décisions figées 3 à 6).

Ce module rassemble ce que tous les scripts d'expérience, l'outil réutilisable
(`src/approche_ueba.py`) et les tests doivent faire exactement de la même
façon : découpage chronologique, préparation des entrées journalières et des
fenêtres, chargement des variables, réglages retenus par Optuna, entraînement
d'un modèle, rangs centiles et choix des poids du modèle final sur la
validation. Les scripts de `experiments/` l'importent ; ils ne redéfinissent
plus ces fonctions.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

from src.config import (
    HOLDOUT_BUFFER_DAYS,
    HOLDOUT_TRAIN_FRACTION,
    HOLDOUT_VALIDATION_FRACTION,
    MODEL_HYPERPARAMS,
    RESULTS_DIR,
    SEQUENCE_MODELS,
    WINDOW_SIZE,
)
from src.data.feature_sets import FEATURE_SETS
from src.data.features import build_daily_features, build_windows
from src.data.splits import HoldoutSplit, chronological_split_with_buffer
from src.data.ueba_features import build_ueba_features

Part = dict[str, np.ndarray]

# Graines du modèle final : chaque modèle est moyenné sur ces 5 graines.
ENSEMBLE_SEEDS: tuple[int, ...] = (42, 43, 44, 45, 46)
# Poids (xgboost, lstm, gru) essayés pour le modèle final : pas de 0,1, somme 1.
WEIGHT_GRID = [
    (a / 10, b / 10, round(1 - a / 10 - b / 10, 1))
    for a in range(11) for b in range(11 - a)
]


# ---------------------------------------------------------------------------
# Données et découpage
# ---------------------------------------------------------------------------
def load_features(feature_names: list[str]) -> pd.DataFrame:
    """Table jour-utilisateur, complétée des variables UEBA si le jeu en utilise."""
    features = build_daily_features()
    missing = [name for name in feature_names if name not in features.columns]
    if missing:
        ueba = build_ueba_features(features)
        features = features.merge(ueba, on=["user", "date"], how="left", validate="one_to_one")
        still = [name for name in feature_names if name not in features.columns]
        if still:
            raise KeyError(f"Variables introuvables : {still}")
    return features


def holdout(features: pd.DataFrame) -> HoldoutSplit:
    """Découpage 55/15/30 avec zone tampon de 14 jours et rattachement des incidents."""
    return chronological_split_with_buffer(
        features,
        HOLDOUT_TRAIN_FRACTION,
        HOLDOUT_VALIDATION_FRACTION,
        buffer_days=HOLDOUT_BUFFER_DAYS,
    )


def split_partitions(features: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Entraînement, validation et test du découpage principal."""
    split = holdout(features)
    return split.train, split.validation, split.test


def daily_part(frame: pd.DataFrame, feature_names: list[str]) -> Part:
    """Entrées d'un modèle journalier : variables, étiquettes et identifiants."""
    return {
        "X": frame[feature_names].to_numpy(dtype=np.float32),
        "y": frame["label"].to_numpy(dtype=int),
        "user": frame["user"].to_numpy(),
        "date": pd.to_datetime(frame["date"]).to_numpy(),
        "scenario": frame["scenario"].to_numpy(dtype=int),
    }


def window_parts(windows: dict[str, np.ndarray], splits: tuple[pd.DataFrame, ...]) -> list[Part]:
    """Répartit les fenêtres (construites sur l'historique complet) selon le
    couple (utilisateur, dernier jour) : une fenêtre n'est retenue que si son
    dernier jour appartient à la partition, ce qui applique aussi la zone
    tampon et le retrait des incidents déjà vus."""
    keys = pd.MultiIndex.from_arrays(
        [windows["user"].astype(str), pd.to_datetime(windows["date"])]
    )
    parts = []
    for frame in splits:
        members = pd.MultiIndex.from_arrays(
            [frame["user"].astype(str), pd.to_datetime(frame["date"])]
        )
        mask = np.asarray(keys.isin(members))
        parts.append({key: value[mask] for key, value in windows.items()})
    return parts


@dataclass
class Parts:
    feature_set: str
    feature_names: list[str]
    daily: list[Part]
    windows: list[Part]
    window_size: int = WINDOW_SIZE

    def for_model(self, name: str) -> list[Part]:
        return self.windows if name in SEQUENCE_MODELS else self.daily


def load_parts(feature_set: str, window_size: int = WINDOW_SIZE) -> Parts:
    """Entrées des trois partitions pour un jeu de variables."""
    names = FEATURE_SETS[feature_set]
    features = load_features(names)
    splits = split_partitions(features)
    daily = [daily_part(frame, names) for frame in splits]
    windows = window_parts(
        build_windows(features, window_size=window_size, feature_names=names), splits
    )
    return Parts(feature_set, names, daily, windows, window_size)


# ---------------------------------------------------------------------------
# Réglages et entraînement
# ---------------------------------------------------------------------------
def search_suffix(feature_set: str, window_size: int = WINDOW_SIZE) -> str:
    """Suffixe des fichiers Optuna : `<jeu>` ou `<jeu>_w<taille>` si la fenêtre
    des modèles séquentiels diffère de `WINDOW_SIZE`."""
    return feature_set if window_size == WINDOW_SIZE else f"{feature_set}_w{window_size}"


def tuned_params(name: str, feature_set: str, window_size: int = WINDOW_SIZE) -> tuple[dict[str, Any], str]:
    """Paramètres Optuna s'ils existent pour ce jeu (et cette fenêtre pour les
    modèles séquentiels), sinon ceux du benchmark."""
    params = dict(MODEL_HYPERPARAMS[name])
    suffix = search_suffix(feature_set, window_size if name in SEQUENCE_MODELS else WINDOW_SIZE)
    path = RESULTS_DIR / f"hyperparam_search_{suffix}.json"
    if path.exists():
        best = json.loads(path.read_text(encoding="utf-8")).get(name)
        if best:
            found = dict(best["params"])
            if "hidden_sizes" in found:
                found["hidden_sizes"] = tuple(found["hidden_sizes"])
            params.update(found)
            return params, "optuna"
    return params, "défaut"


def seed_everything(seed: int) -> None:
    import torch

    np.random.seed(seed)
    torch.manual_seed(seed)


def fit_model(name: str, params: dict[str, Any], train: Part, validation: Part, seed: int):
    """Entraîne un modèle comme le benchmark. La graine fixe `random_state`
    lorsque le modèle en a un, ainsi que l'initialisation de PyTorch ; les
    sous-échantillonnages internes du train gardent leur graine (42), si bien
    que la variabilité mesurée est celle de l'algorithme, à données fixées."""
    from src.models import MODEL_REGISTRY

    params = dict(params)
    if "random_state" in params:
        params["random_state"] = seed
    seed_everything(seed)
    model = MODEL_REGISTRY[name](**params)
    kwargs = {}
    if name in ("mlp", "lstm", "gru"):
        kwargs["validation_data"] = (validation["X"], validation["y"])
    model.fit(train["X"], train["y"], **kwargs)
    return model


# ---------------------------------------------------------------------------
# Modèle final
# ---------------------------------------------------------------------------
def percentile_rank(scores: np.ndarray) -> np.ndarray:
    """Rang centile de chaque score au sein du tableau (0 à 1)."""
    return rankdata(scores) / len(scores)


def rank_against(reference: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Rang centile de chaque score par rapport à une distribution de référence
    (la validation) : part des scores de référence inférieurs ou égaux. C'est
    le calcul utilisable en production, où les journées futures sont inconnues."""
    reference = np.sort(np.asarray(reference, dtype=float))
    return np.searchsorted(reference, np.asarray(scores, dtype=float), side="right") / len(reference)


def choose_weights(validation: pd.DataFrame) -> tuple[tuple[float, float, float], float]:
    """Poids (xgboost, lstm, gru) maximisant l'AUC-PR de validation."""
    y = validation["label"].to_numpy()
    X = validation[["xgboost", "lstm", "gru"]].to_numpy()
    best = max(WEIGHT_GRID, key=lambda w: average_precision_score(y, X @ np.asarray(w)))
    return best, float(average_precision_score(y, X @ np.asarray(best)))
