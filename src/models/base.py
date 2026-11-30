"""
Interface commune aux onze modèles de l'étude comparative.

C'est cette abstraction qui permet à src/evaluation/protocol.py, aux métriques et
aux pages Streamlit de traiter tous les modèles de façon identique, alors qu'ils
ne partagent aucun mécanisme mathématique. C'est aussi elle qui règle la
difficulté méthodologique numéro deux de l'introduction v6, §2 : « les modèles ne
produisent pas tous la même chose [...] pour les comparer honnêtement, il faut
les ramener à une même règle de décision ». Tous les modèles exposent donc un
score dans [0, 1] où une valeur élevée signifie « plus suspect », calibré sur
l'entraînement.

Paradigmes d'apprentissage (tableau 5 du chapitre 1) :

  - "supervised"       le modèle reçoit les étiquettes à l'entraînement ;
  - "unsupervised"     le modèle ne reçoit jamais les étiquettes ;
  - "semi_supervised"  le modèle n'est entraîné que sur les journées normales et
                       tient pour suspect ce qu'il explique mal.

Chaque sous-classe déclare son paradigme et, si elle consomme une séquence de
jours plutôt qu'un vecteur agrégé, `consumes_sequences = True`.
"""
from __future__ import annotations

import abc
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np

SUPERVISED = "supervised"
UNSUPERVISED = "unsupervised"
SEMI_SUPERVISED = "semi_supervised"
PARADIGMS = (SUPERVISED, UNSUPERVISED, SEMI_SUPERVISED)

# Bornes de percentile utilisées pour ramener les scores bruts dans [0, 1].
_CALIBRATION_PERCENTILES = (1.0, 99.0)


def normalise_scores(raw: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Ramène des scores bruts dans [0, 1] à partir de bornes de référence.

    Si les bornes sont confondues (un modèle qui produit la même valeur partout,
    ou un score constant sur l'échantillon de calibrage), on retombe sur les
    extrêmes de l'échantillon courant plutôt que de renvoyer une constante nulle,
    qui ferait silencieusement disparaître le modèle des comparaisons.
    """
    raw = np.asarray(raw, dtype=float)
    if hi - lo <= 1e-12:
        lo, hi = float(np.min(raw)), float(np.max(raw))
    if hi - lo <= 1e-12:
        return np.zeros_like(raw)
    return np.clip((raw - lo) / (hi - lo), 0.0, 1.0)


class AnomalyModel(abc.ABC):
    """Modèle produisant un score d'atypicité dans [0, 1]."""

    name: str = "base"
    paradigm: str = UNSUPERVISED
    #: True si le modèle attend un tenseur (n, pas_de_temps, variables).
    consumes_sequences: bool = False

    def __init__(self, **hyperparams: Any):
        self.hyperparams = dict(hyperparams)
        self.is_fitted = False
        self._score_lo: float | None = None
        self._score_hi: float | None = None

    # -- capacités ---------------------------------------------------------
    @property
    def requires_labels(self) -> bool:
        """Le modèle a-t-il besoin des étiquettes pour s'entraîner ?"""
        return self.paradigm == SUPERVISED

    @property
    def trains_on_normal_only(self) -> bool:
        """Le modèle doit-il être entraîné uniquement sur les journées normales ?"""
        return self.paradigm == SEMI_SUPERVISED

    def training_subset(
        self, X: np.ndarray, y: np.ndarray | None
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Sélectionne les observations d'entraînement autorisées par le paradigme.

        - supervisé : toutes les observations, étiquettes obligatoires ;
        - non supervisé : toutes les observations, étiquettes ignorées ;
        - semi-supervisé : uniquement les journées normales (y == 0).
        """
        if self.paradigm == SUPERVISED:
            if y is None:
                raise ValueError(
                    f"{self.name} est supervisé : les étiquettes sont obligatoires à l'entraînement."
                )
            return X, np.asarray(y, dtype=int)

        if self.paradigm == SEMI_SUPERVISED:
            if y is None:
                # Sans étiquettes on suppose que l'échantillon est déjà normal.
                return X, None
            normal = np.asarray(y, dtype=int) == 0
            return X[normal], None

        return X, None

    # -- apprentissage -----------------------------------------------------
    @abc.abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "AnomalyModel":
        """Entraîne le modèle. `y` est requis pour le paradigme supervisé."""

    @abc.abstractmethod
    def raw_score(self, X: np.ndarray) -> np.ndarray:
        """Score brut du modèle : probabilité, distance, erreur de reconstruction.
        Plus la valeur est élevée, plus l'observation est suspecte."""

    # -- scores ------------------------------------------------------------
    def score(self, X: np.ndarray) -> np.ndarray:
        """Score normalisé dans [0, 1] selon l'échelle apprise à l'entraînement."""
        raw = np.asarray(self.raw_score(X), dtype=float)
        if self._score_lo is None or self._score_hi is None:
            # Compatibilité avec les points de contrôle non recalibrés.
            lo, hi = (float(value) for value in np.percentile(raw, _CALIBRATION_PERCENTILES))
        else:
            lo, hi = self._score_lo, self._score_hi
        return normalise_scores(raw, lo, hi)

    def fit_score_calibration(self, X: np.ndarray) -> "AnomalyModel":
        """Fige l'échelle des scores sur des observations d'entraînement.

        Appelée explicitement après `fit`, sur les données d'entraînement, afin
        que le seuil de décision ait le même sens pour les onze modèles.
        """
        raw = np.asarray(self.raw_score(X), dtype=float)
        lo, hi = np.percentile(raw, _CALIBRATION_PERCENTILES)
        self._score_lo, self._score_hi = float(lo), float(hi)
        return self

    def predict(self, X: np.ndarray, threshold: float) -> np.ndarray:
        return (self.score(X) >= threshold).astype(int)

    # -- persistance -------------------------------------------------------
    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        meta = {
            "name": self.name,
            "paradigm": self.paradigm,
            "hyperparams": self.hyperparams,
            "is_fitted": self.is_fitted,
        }
        path.with_suffix(".json").write_text(
            json.dumps(meta, indent=2, default=str), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: Path) -> "AnomalyModel":
        return joblib.load(path)

    def __repr__(self) -> str:  # pragma: no cover - confort de débogage
        return f"<{type(self).__name__} name={self.name!r} paradigm={self.paradigm!r}>"
