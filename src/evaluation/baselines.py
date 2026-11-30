"""Baselines simples et explicables pour contextualiser les modèles UEBA."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.features import FEATURE_NAMES

BASELINE_NAMES = {
    "baseline_volume": "Baseline — volume d'activité",
    "baseline_off_hours": "Baseline — horaires inhabituels",
    "baseline_profile": "Baseline — écart au profil",
}


def _normalize(raw: np.ndarray, reference: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(reference, [1, 99])
    if hi <= lo:
        return np.zeros_like(raw, dtype=float)
    return np.clip((raw - lo) / (hi - lo), 0.0, 1.0)


def fit_baselines(train: pd.DataFrame) -> dict[str, dict[str, object]]:
    """Calcule les statistiques des règles uniquement sur la période train."""
    volume_train = train["n_events_total"].to_numpy(dtype=float)
    off_hours_train = train["ratio_off_hours_logon"].to_numpy(dtype=float)
    feature_medians = train[FEATURE_NAMES].median()
    feature_scales = (train[FEATURE_NAMES] - feature_medians).abs().mean().replace(0, 1.0)
    train_deviations = (
        (train[FEATURE_NAMES].reset_index(drop=True) - feature_medians) / feature_scales
    ).abs().mean(axis=1).to_numpy(dtype=float)
    return {
        "baseline_volume": {"reference": volume_train},
        "baseline_off_hours": {"reference": off_hours_train},
        "baseline_profile": {
            "medians": feature_medians,
            "scales": feature_scales,
            "reference": train_deviations,
        },
    }


def score_baselines(
    test: pd.DataFrame,
    fitted: dict[str, dict[str, object]],
) -> dict[str, np.ndarray]:
    """Retourne des scores normalisés dans [0, 1] pour chaque règle."""
    volume_raw = test["n_events_total"].to_numpy(dtype=float)
    off_hours_raw = test["ratio_off_hours_logon"].to_numpy(dtype=float)
    profile = fitted["baseline_profile"]
    medians = profile["medians"]
    scales = profile["scales"]
    deviations = (
        (test[FEATURE_NAMES].reset_index(drop=True) - medians) / scales
    ).abs()
    profile_raw = deviations.mean(axis=1).to_numpy(dtype=float)
    return {
        "baseline_volume": _normalize(
            volume_raw, fitted["baseline_volume"]["reference"]
        ),
        "baseline_off_hours": _normalize(
            off_hours_raw, fitted["baseline_off_hours"]["reference"]
        ),
        "baseline_profile": _normalize(
        profile_raw, fitted["baseline_profile"]["reference"],
        ),
    }
