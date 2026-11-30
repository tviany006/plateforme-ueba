"""
Isolation Forest (Liu, Ting et Zhou, 2008) — famille "distance / isolement"
(cf. mémoire, chapitre 1, section 1.1-II-3, équation 1.7).

Consomme directement le vecteur de features agrégées par jour (pas de fenêtre
glissante) : chaque ligne (utilisateur, jour) est une observation indépendante.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest as SkIsolationForest
from sklearn.preprocessing import StandardScaler

from src.models.base import AnomalyModel


class IsolationForestModel(AnomalyModel):
    name = "isolation_forest"

    def __init__(self, **hyperparams):
        super().__init__(**hyperparams)
        self._model = SkIsolationForest(**hyperparams)
        self._scaler = StandardScaler()

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "IsolationForestModel":
        self.n_fit_samples = len(X)
        self._model.fit(self._scaler.fit_transform(X))
        self.is_fitted = True
        return self

    def raw_score(self, X: np.ndarray) -> np.ndarray:
        # score_samples : plus c'est bas, plus c'est anormal -> on inverse le signe
        # pour respecter la convention du projet ("plus haut = plus suspect").
        return -self._model.score_samples(self._scaler.transform(X))

    def feature_importance(self, X: np.ndarray, feature_names: list[str]) -> dict[str, float]:
        """Approximation simple de l'importance des variables : corrélation entre
        chaque variable et le score d'anomalie sur l'échantillon fourni. Utilisée
        par la page Explicabilité (pas un SHAP complet, cf. mémoire, résumé :
        « explicabilité légère »)."""
        scores = self.score(X)
        importances = {}
        for j, name in enumerate(feature_names):
            col = X[:, j]
            if np.std(col) == 0:
                importances[name] = 0.0
            else:
                importances[name] = float(np.corrcoef(col, scores)[0, 1])
        return importances
