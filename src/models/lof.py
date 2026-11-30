"""Local Outlier Factor pour la détection non supervisée."""
from __future__ import annotations

import numpy as np
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

from src.models.base import AnomalyModel


class LOFModel(AnomalyModel):
    """Détecte les observations dont la densité locale diffère de leurs voisins."""

    name = "lof"

    def __init__(self, **hyperparams):
        super().__init__(**hyperparams)
        self.max_train_samples = int(hyperparams.pop("max_train_samples", 20_000))
        self._scaler = StandardScaler()
        self._model = LocalOutlierFactor(
            novelty=True,
            n_neighbors=min(int(hyperparams.get("n_neighbors", 35)), self.max_train_samples - 1),
            **{key: value for key, value in hyperparams.items() if key != "n_neighbors"},
        )

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "LOFModel":
        if len(X) > self.max_train_samples:
            rng = np.random.default_rng(self.hyperparams.get("random_state", 42))
            X = X[rng.choice(len(X), self.max_train_samples, replace=False)]
        self.n_fit_samples = len(X)
        Xs = self._scaler.fit_transform(X)
        self._model.fit(Xs)
        self.is_fitted = True
        return self

    def raw_score(self, X: np.ndarray) -> np.ndarray:
        # decision_function est élevé pour les observations normales.
        return -self._model.decision_function(self._scaler.transform(X))
