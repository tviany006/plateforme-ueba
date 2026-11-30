"""
Découpage walk-forward (chapitre 3, section 3.4).

Contrairement à un simple split chronologique 80/20 (la limite reprochée à
Alkharabsheh et al., 2026 dans le mémoire, section 2.2), le walk-forward glisse
une fenêtre entraînement/test le long du temps, sans jamais entraîner sur des
données postérieures au test — c'est ce protocole qui permet de mesurer H2
(dégradation de performance dans le temps).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import N_WALK_FORWARD_WINDOWS, WALK_FORWARD_TEST_DAYS, WALK_FORWARD_TRAIN_DAYS


@dataclass
class WalkForwardWindow:
    window_id: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def generate_walk_forward_windows(dates: pd.Series) -> list[WalkForwardWindow]:
    """Découpe la plage temporelle disponible en fenêtres successives
    entraînement -> test, sans chevauchement du test sur l'entraînement suivant."""
    day0 = dates.min().normalize()
    windows = []
    for k in range(N_WALK_FORWARD_WINDOWS):
        # Fenêtres expansives : le premier test commence après une période
        # d'apprentissage suffisante, puis les tests avancent sans chevauchement.
        train_start = day0
        train_end = day0 + pd.Timedelta(
            days=WALK_FORWARD_TRAIN_DAYS + k * WALK_FORWARD_TEST_DAYS
        )
        test_start = train_end
        test_end = test_start + pd.Timedelta(days=WALK_FORWARD_TEST_DAYS)
        if test_end > dates.max() + pd.Timedelta(days=1):
            break
        windows.append(WalkForwardWindow(k + 1, train_start, train_end, test_start, test_end))
    return windows


def split_by_window(feats: pd.DataFrame, window: WalkForwardWindow) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = feats[(feats["date"] >= window.train_start) & (feats["date"] < window.train_end)]
    test = feats[(feats["date"] >= window.test_start) & (feats["date"] < window.test_end)]
    return train, test


def chronological_holdout(feats: pd.DataFrame, train_fraction: float = 0.7) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split chronologique unique (utilisé par run_training.py pour Q1, et par
    la page Explicabilité pour reproduire le même jeu de test)."""
    cutoff = feats["date"].quantile(train_fraction)
    return feats[feats["date"] < cutoff], feats[feats["date"] >= cutoff]


@dataclass
class HoldoutSplit:
    """Partitions train / validation / test et trace de ce qui a été retiré."""

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    boundaries: dict[str, pd.Timestamp]
    dropped_rows: dict[str, int]
    incidents: pd.DataFrame

    def summary(self) -> pd.DataFrame:
        """Effectifs par partition : lignes, journées positives, initiés par scénario."""
        rows = []
        for name in ("train", "validation", "test"):
            frame = getattr(self, name)
            positives = frame[frame["label"] == 1]
            row = {
                "partition": name,
                "start": frame["date"].min(),
                "end": frame["date"].max(),
                "rows": len(frame),
                "positive_days": int(frame["label"].sum()),
                "insiders": positives["user"].nunique(),
                "dropped_rows": self.dropped_rows.get(name, 0),
            }
            for scenario, count in positives.groupby("scenario")["user"].nunique().items():
                row[f"insiders_scenario_{scenario}"] = int(count)
            rows.append(row)
        return pd.DataFrame(rows).fillna(0)


def chronological_split_with_buffer(
    feats: pd.DataFrame,
    train_fraction: float,
    validation_fraction: float,
    buffer_days: int = 14,
) -> HoldoutSplit:
    """Découpage chronologique train / validation / test avec zone tampon et
    rattachement des incidents.

    1. Les bornes sont les quantiles des dates distinctes (comme le découpage
       60/10/30 d'origine).
    2. Zone tampon : les `buffer_days` premiers jours de la validation et du
       test sont retirés, pour que le comportement des jours précédant une
       frontière ne serve pas à la fois à l'apprentissage et à l'évaluation.
    3. Rattachement des incidents : un incident (initié, scénario) appartient
       à la partition qui contient sa première journée malveillante. Ses
       journées situées dans une partition ultérieure, jusqu'à sa dernière
       journée malveillante, sont retirées de cette partition. Sinon, le début
       d'une attaque fixe le seuil (validation) et sa suite est évaluée (test).
    """
    dates = np.sort(feats["date"].dropna().unique())
    if len(dates) < 3:
        raise ValueError("Le découpage exige au moins trois dates distinctes.")
    train_end = pd.Timestamp(dates[int(len(dates) * train_fraction)])
    validation_end = pd.Timestamp(
        dates[int(len(dates) * (train_fraction + validation_fraction))]
    )
    buffer = pd.Timedelta(days=buffer_days)
    starts = {
        "train": pd.Timestamp(dates[0]),
        "validation": train_end + buffer,
        "test": validation_end + buffer,
    }
    ends = {"train": train_end, "validation": validation_end, "test": None}

    def partition_of(day: pd.Timestamp) -> str:
        if day < train_end:
            return "train"
        return "validation" if day < validation_end else "test"

    positives = feats[feats["label"] == 1]
    incidents = (
        positives.groupby(["user", "scenario"])["date"]
        .agg(first_day="min", last_day="max", positive_days="count")
        .reset_index()
    )
    incidents["partition"] = incidents["first_day"].map(partition_of)

    order = ["train", "validation", "test"]
    parts: dict[str, pd.DataFrame] = {}
    dropped: dict[str, int] = {}
    for name in order:
        mask = feats["date"] >= starts[name]
        if ends[name] is not None:
            mask &= feats["date"] < ends[name]
        in_window = mask.sum()
        later = incidents[incidents["partition"].map(order.index) < order.index(name)]
        for incident in later.itertuples(index=False):
            mask &= ~(
                (feats["user"] == incident.user) & (feats["date"] <= incident.last_day)
            )
        parts[name] = feats[mask]
        dropped[name] = int(in_window - mask.sum())

    if any(part.empty for part in parts.values()):
        raise ValueError("Le découpage chronologique a produit une partition vide.")
    return HoldoutSplit(
        train=parts["train"],
        validation=parts["validation"],
        test=parts["test"],
        boundaries={
            "train_end": train_end,
            "validation_start": starts["validation"],
            "validation_end": validation_end,
            "test_start": starts["test"],
        },
        dropped_rows=dropped,
        incidents=incidents,
    )
