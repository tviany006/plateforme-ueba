"""One-Class SVM semi-supervisé, entraîné sur les jours normaux."""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from src.models.base import AnomalyModel, SEMI_SUPERVISED


class OneClassSVMModel(AnomalyModel):
    name = "one_class_svm"
    paradigm = SEMI_SUPERVISED

    def __init__(self, **hyperparams: Any):
        super().__init__(**hyperparams)
        self.max_train_samples = int(hyperparams.pop("max_train_samples", 5_000))
        self._scaler = StandardScaler()
        self._model = OneClassSVM(**hyperparams)

    def fit(
        self, X: np.ndarray, y: np.ndarray | None = None, **_: Any
    ) -> "OneClassSVMModel":
        X, _ = self.training_subset(np.asarray(X), y)
        if len(X) == 0:
            raise ValueError("One-Class SVM ne dispose d'aucun exemple normal pour l'entraînement.")
        if len(X) > self.max_train_samples:
            rng = np.random.default_rng(self.hyperparams.get("random_state", 42))
            X = X[rng.choice(len(X), self.max_train_samples, replace=False)]
        self.n_fit_samples = len(X)
        X_scaled = self._scaler.fit_transform(X)
        self._model.fit(X_scaled)
        self.is_fitted = True
        return self

    def raw_score(self, X: np.ndarray) -> np.ndarray:
        values = self._scaler.transform(X)
        if len(values) == 0:
            return np.empty(0, dtype=float)
        scores = [
            self._model.decision_function(values[start : start + 2048]).reshape(-1)
            for start in range(0, len(values), 2048)
        ]
        return -np.concatenate(scores)
