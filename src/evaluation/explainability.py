"""
ANCIEN PROTOCOLE — module conservé pour traçabilité, utilisé seulement par les scripts
archivés (experiments/run_training.py, run_walk_forward.py, …) et par le benchmark
historique. N'intervient dans aucun résultat actuel du mémoire.

Explicabilité (cf. mémoire, résumé : « explicabilité légère », et section 5).

Les 3 modèles n'ont pas la même notion d'explicabilité (cf. discussion de la
page 6 de l'app) : il serait trompeur de leur appliquer un SHAP générique
identique. Ce module fournit, pour chaque modèle, la vue la plus fidèle à son
propre mécanisme de décision.
"""
from __future__ import annotations

import numpy as np

from src.data.features import FEATURE_NAMES
from src.models.isolation_forest import IsolationForestModel
from src.models.kmeans_peer_group import KMeansPeerGroupModel
from src.models.lstm_autoencoder import LSTMAutoencoderModel


def feature_contributions(model, X: np.ndarray) -> dict[str, float]:
    """Retourne, pour un modèle donné, un score de contribution par variable
    (plus la valeur est élevée, plus la variable pèse dans le verdict)."""
    if isinstance(model, IsolationForestModel):
        return model.feature_importance(X, FEATURE_NAMES)

    if isinstance(model, KMeansPeerGroupModel):
        contrib = model.distance_per_feature(X).mean(axis=0)
        return dict(zip(FEATURE_NAMES, contrib.tolist()))

    if isinstance(model, LSTMAutoencoderModel):
        contrib = model.error_per_feature(X).mean(axis=0)
        return dict(zip(FEATURE_NAMES, contrib.tolist()))

    raise TypeError(f"Modèle non reconnu pour l'explicabilité : {type(model)}")


def top_contributors(model, X: np.ndarray, k: int = 5) -> list[tuple[str, float]]:
    contrib = feature_contributions(model, X)
    return sorted(contrib.items(), key=lambda kv: abs(kv[1]), reverse=True)[:k]
