"""Classifieurs supervisés classiques pour le benchmark UEBA."""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.models.base import AnomalyModel, SUPERVISED


def _stratified_indices(y: np.ndarray, max_samples: int) -> np.ndarray:
    if len(y) <= max_samples:
        return np.arange(len(y))
    from sklearn.model_selection import StratifiedShuffleSplit

    split = StratifiedShuffleSplit(
        n_splits=1, train_size=max_samples, random_state=42
    )
    selected, _ = next(split.split(np.zeros((len(y), 1)), y))
    return selected


class _SklearnClassifier(AnomalyModel):
    paradigm = SUPERVISED
    scale_features = True

    def __init__(self, **hyperparams: Any):
        super().__init__(**hyperparams)
        self._scaler = StandardScaler()
        self._model = self._make_estimator(dict(hyperparams))

    def _make_estimator(self, params: dict[str, Any]):
        raise NotImplementedError

    def _fit_indices(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.arange(len(X))

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray | None = None,
        sample_weight: np.ndarray | None = None,
        **_: Any,
    ) -> "_SklearnClassifier":
        X = np.asarray(X, dtype=np.float32)
        if y is None:
            raise ValueError(f"{self.name} nécessite les labels d'entraînement.")
        y = np.asarray(y, dtype=int)
        if len(X) != len(y) or np.unique(y).size < 2:
            raise ValueError(f"{self.name} requiert X et y alignés contenant les deux classes.")
        if sample_weight is not None and len(sample_weight) != len(y):
            raise ValueError(f"{self.name} requiert un poids par observation.")
        indices = self._fit_indices(X, y)
        X_fit, y_fit = X[indices], y[indices]
        self.n_fit_samples = len(indices)
        X_fit_scaled = self._scaler.fit_transform(X_fit) if self.scale_features else X_fit
        if sample_weight is None:
            self._model.fit(X_fit_scaled, y_fit)
        else:
            self._model.fit(
                X_fit_scaled, y_fit, sample_weight=np.asarray(sample_weight, dtype=float)[indices]
            )
        self.is_fitted = True
        return self

    def raw_score(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        values = self._scaler.transform(X) if self.scale_features else X
        if len(values) == 0:
            return np.empty(0, dtype=float)
        if hasattr(self._model, "predict_proba"):
            positive_index = int(np.flatnonzero(self._model.classes_ == 1)[0])
            return self._model.predict_proba(values)[:, positive_index]
        if isinstance(self._model, SVC):
            decision = np.concatenate(
                [
                    np.asarray(self._model.decision_function(values[start : start + 2048]))
                    for start in range(0, len(values), 2048)
                ]
            )
        else:
            decision = np.asarray(self._model.decision_function(values), dtype=float)
        return decision if self._model.classes_[-1] == 1 else -decision


class LogisticRegressionModel(_SklearnClassifier):
    name = "logistic_regression"

    def _make_estimator(self, params: dict[str, Any]):
        return LogisticRegression(**params)


class RandomForestModel(_SklearnClassifier):
    name = "random_forest"
    scale_features = False

    def __init__(self, **hyperparams: Any):
        self.max_train_samples = int(hyperparams.pop("max_train_samples", 50_000))
        super().__init__(**hyperparams)

    def _make_estimator(self, params: dict[str, Any]):
        return RandomForestClassifier(**params)

    def _fit_indices(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        return _stratified_indices(y, self.max_train_samples)


class XGBoostModel(_SklearnClassifier):
    name = "xgboost"
    scale_features = False

    def _make_estimator(self, params: dict[str, Any]):
        from xgboost import XGBClassifier

        return XGBClassifier(**params)

    def fit(
        self, X: np.ndarray, y: np.ndarray | None = None, **kwargs: Any
    ) -> "XGBoostModel":
        if y is None:
            raise ValueError("xgboost nécessite les labels d'entraînement.")
        params = self._model.get_params()
        if params.get("scale_pos_weight") == "auto":
            positives = int(np.count_nonzero(y))
            if positives == 0 or positives == len(y):
                raise ValueError("xgboost nécessite des exemples des deux classes.")
            self._model.set_params(scale_pos_weight=(len(y) - positives) / positives)
        super().fit(X, y, **kwargs)
        return self


class SVMModel(_SklearnClassifier):
    name = "svm"

    def __init__(self, **hyperparams: Any):
        self.max_train_samples = int(hyperparams.pop("max_train_samples", 5_000))
        super().__init__(**hyperparams)

    def _make_estimator(self, params: dict[str, Any]):
        # probability est déjà False par défaut ; le passer explicitement est déprécié (scikit-learn 1.9).
        return SVC(**params)

    def _fit_indices(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        return _stratified_indices(y, self.max_train_samples)
