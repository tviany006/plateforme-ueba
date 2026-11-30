"""
ANCIEN PROTOCOLE — module conservé pour traçabilité, utilisé seulement par les scripts
archivés (experiments/run_training.py, run_walk_forward.py, …) et par le benchmark
historique. N'intervient dans aucun résultat actuel du mémoire.

K-means en tant qu'analyse en groupes de pairs (peer group analysis) — famille
"distance" (cf. mémoire, chapitre 1, section 1.1-II-2, équation 1.6).

Principe : les utilisateurs sont regroupés en K groupes de pairs (rôles/usages
comportementaux similaires) ; le score d'anomalie d'une observation est sa
distance au centroïde de son groupe. Un utilisateur qui s'éloigne de son propre
groupe de pairs est jugé suspect, même si son comportement reste "normal" dans
l'absolu par rapport à l'ensemble de la population.
"""
from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from src.models.base import AnomalyModel


class KMeansPeerGroupModel(AnomalyModel):
    name = "kmeans_peer_group"

    def __init__(self, **hyperparams):
        super().__init__(**hyperparams)
        self._scaler = StandardScaler()
        self._model = KMeans(n_init=10, **hyperparams)

    def fit(self, X: np.ndarray) -> "KMeansPeerGroupModel":
        Xs = self._scaler.fit_transform(X).astype(np.float64, copy=False)
        self._model.fit(Xs)
        self.is_fitted = True
        return self

    def raw_score(self, X: np.ndarray) -> np.ndarray:
        dtype = self._model.cluster_centers_.dtype if hasattr(self._model, "cluster_centers_") else np.float64
        Xs = self._scaler.transform(X).astype(dtype, copy=False)
        cluster = self._model.predict(Xs)
        centroids = self._model.cluster_centers_[cluster]
        return np.linalg.norm(Xs - centroids, axis=1)

    def peer_group_of(self, X: np.ndarray) -> np.ndarray:
        """Renvoie le groupe de pairs (0..K-1) de chaque observation — utile pour
        la page Explicabilité (« à quel groupe cet utilisateur appartient-il ? »)."""
        dtype = self._model.cluster_centers_.dtype if hasattr(self._model, "cluster_centers_") else np.float64
        Xs = self._scaler.transform(X).astype(dtype, copy=False)
        return self._model.predict(Xs)

    def distance_per_feature(self, X: np.ndarray) -> np.ndarray:
        """Contribution de chaque variable à la distance au centroïde (utile
        pour l'explicabilité : quelle dimension éloigne le plus l'utilisateur de
        son groupe de pairs)."""
        dtype = self._model.cluster_centers_.dtype if hasattr(self._model, "cluster_centers_") else np.float64
        Xs = self._scaler.transform(X).astype(dtype, copy=False)
        cluster = self._model.predict(Xs)
        centroids = self._model.cluster_centers_[cluster]
        return (Xs - centroids) ** 2
