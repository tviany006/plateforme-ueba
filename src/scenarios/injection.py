"""
Description des 3 scénarios de menace injectés dans le jeu de données (cf.
mémoire, introduction §3, et src.data.synthetic pour le mécanisme d'injection
lorsque le vrai CERT r4.2 n'est pas disponible).
"""
from __future__ import annotations

import pandas as pd

from src.data.loader import known_insiders

SCENARIO_DESCRIPTIONS = {
    "exfiltration_progressive": (
        "Transferts de fichiers vers des supports amovibles en hausse progressive, "
        "combinés à des connexions de plus en plus fréquentes hors des horaires "
        "habituels — une dérive lente plutôt qu'un pic isolé."
    ),
    "vol_identifiants": (
        "Recrudescence soudaine de connexions, souvent hors horaires, cohérente "
        "avec l'utilisation d'un identifiant compromis par un tiers plutôt qu'un "
        "changement d'habitude de l'utilisateur légitime."
    ),
    "sabotage": (
        "Combinaison d'accès à des fichiers sensibles et de navigation web inhabituelle "
        "sur une courte période, typique d'une action ponctuelle et délibérée."
    ),
    "1": (
        "Exfiltration progressive : activité inhabituelle et transferts vers "
        "des supports ou destinations externes."
    ),
    "2": (
        "Vol d'identifiants : connexions inhabituelles compatibles avec "
        "l'utilisation d'un compte compromis."
    ),
    "3": (
        "Sabotage : activité ponctuelle combinant accès aux fichiers et "
        "comportements web inhabituels."
    ),
}


def scenario_table() -> pd.DataFrame:
    """Table affichée en page 1 : qui, quel scénario, sur quelle période."""
    df = known_insiders().copy()
    scenario_key = df["scenario"].astype(str).str.strip()
    df["description"] = scenario_key.map(SCENARIO_DESCRIPTIONS).fillna(
        "Scénario CERT r4.2 associé à l'utilisateur."
    )

    # Le fichier officiel CERT fournit des dates start/end, tandis que le
    # format synthétique historique fournit start_day/length_days.
    if {"start_day", "length_days"}.issubset(df.columns):
        columns = ["user", "scenario", "start_day", "length_days", "description"]
    elif {"start", "end"}.issubset(df.columns):
        df["start_day"] = pd.to_datetime(df["start"], errors="coerce").dt.strftime(
            "%Y-%m-%d"
        )
        duration = (
            pd.to_datetime(df["end"], errors="coerce")
            - pd.to_datetime(df["start"], errors="coerce")
        ).dt.total_seconds().div(86400).floordiv(1).add(1)
        df["length_days"] = duration.astype("Int64")
        columns = ["user", "scenario", "start_day", "length_days", "description"]
    else:
        raise ValueError(
            "Le fichier des scénarios doit fournir soit "
            "start_day/length_days, soit start/end."
        )

    return df[columns].rename(
        columns={
            "start_day": "Début",
            "length_days": "Durée (jours)",
            "user": "Utilisateur",
            "scenario": "Scénario",
            "description": "Description",
        }
    )
