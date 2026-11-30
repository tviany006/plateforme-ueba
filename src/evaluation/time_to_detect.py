"""
ANCIEN PROTOCOLE — module conservé pour traçabilité, utilisé seulement par les scripts
archivés (experiments/run_training.py, run_walk_forward.py, …) et par le benchmark
historique. N'intervient dans aucun résultat actuel du mémoire.

Time To Detect (TTD) — cf. mémoire, objectifs et Q3.

Pour chaque scénario de menace injecté (exfiltration progressive, vol
d'identifiants, sabotage), on mesure combien de jours après le début réel de
l'activité anormale chaque modèle franchit le seuil de décision. Un modèle peut
avoir une bonne AUC-PR globale tout en détectant plus tardivement qu'un autre :
c'est précisément la tension que Q3 invite à documenter.
"""
from __future__ import annotations

import pandas as pd

from src.data.features import FEATURE_NAMES, build_daily_features, build_windows
from src.data.loader import load_ground_truth


def compute_ttd_curves(models: dict, margin_days: int = 5) -> pd.DataFrame:
    """Retourne, pour chaque (scénario, utilisateur, modèle), la série de scores
    autour du début de la fenêtre de menace (day_since_start négatif = avant
    l'attaque, positif = pendant)."""
    feats = build_daily_features()
    windows = build_windows(feats)
    answers = load_ground_truth()

    rows = []
    for _, r in answers.iterrows():
        user, scenario = r["user"], r["scenario"]
        if {"start", "end"}.issubset(answers.columns):
            attack_start_date = pd.Timestamp(r["start"]).floor("D")
            attack_end_date = pd.Timestamp(r["end"]).floor("D")
            scenario_name = f"r4.2-{scenario}"
        else:
            day0 = feats["date"].min()
            attack_start_date = day0 + pd.Timedelta(days=int(r["start_day"]))
            attack_end_date = attack_start_date + pd.Timedelta(days=int(r["length_days"]))
            scenario_name = scenario
        range_start = attack_start_date - pd.Timedelta(days=margin_days)
        range_end = attack_end_date + pd.Timedelta(days=1)

        udf = feats[(feats["user"] == user) & (feats["date"] >= range_start) & (feats["date"] < range_end)]
        udf = udf.sort_values("date")
        if not udf.empty:
            Xd = udf[FEATURE_NAMES].to_numpy()
            for model_name in ("isolation_forest", "kmeans_peer_group"):
                scores = models[model_name].score(Xd)
                for d, s in zip(udf["date"], scores):
                    rows.append(_row(scenario_name, user, model_name, d, attack_start_date, s))

        w_user_mask = windows["user"] == user
        w_dates = pd.to_datetime(windows["date"][w_user_mask])
        in_range = (w_dates >= range_start) & (w_dates < range_end)
        Xw = windows["X"][w_user_mask][in_range]
        if len(Xw):
            scores = models["lstm_autoencoder"].score(Xw)
            for d, s in zip(w_dates[in_range], scores):
                rows.append(_row(scenario_name, user, "lstm_autoencoder", d, attack_start_date, s))

    return pd.DataFrame(rows)


def _row(scenario, user, model, date, attack_start, score) -> dict:
    return {
        "scenario": scenario, "user": user, "model": model, "date": date,
        "day_since_start": (pd.Timestamp(date) - attack_start).days, "score": float(score),
    }


def summarize_ttd(curves: pd.DataFrame, threshold: float = 0.75) -> pd.DataFrame:
    """Pour chaque (scénario, modèle, utilisateur) : premier jour >= 0 où le
    score dépasse le seuil (NaN si jamais détecté dans la fenêtre observée)."""
    detected = curves[(curves["day_since_start"] >= 0) & (curves["score"] >= threshold)]
    first_detection = (
        detected.groupby(["scenario", "model", "user"])["day_since_start"].min().reset_index()
        .rename(columns={"day_since_start": "ttd_days"})
    )
    all_combos = curves[["scenario", "model", "user"]].drop_duplicates()
    return all_combos.merge(first_detection, on=["scenario", "model", "user"], how="left")
