"""
Génère un jeu de données synthétique qui imite le schéma du CERT Insider Threat
Dataset r4.2 (logon.csv, device.csv, http.csv, email.csv, file.csv, insiders.csv).

Objectif : permettre de faire tourner tout le pipeline (features -> modèles ->
walk-forward -> app) sans attendre le téléchargement du vrai dataset CERT, qui
pèse plusieurs Go et nécessite une demande d'accès. Une fois le vrai r4.2
disponible dans data/r4.2/, loader.py bascule automatiquement dessus.

Ce module n'a AUCUNE vocation à produire des résultats cités dans le mémoire :
il sert uniquement au développement et à la démonstration de l'app.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DATA_DIR, SEED, SYNTHETIC_SCENARIOS

N_USERS = 350
N_DAYS = 120
N_INSIDERS = 12
WORKDAY_START, WORKDAY_END = 8, 18


def _rng() -> np.random.Generator:
    return np.random.default_rng(SEED)


def _user_ids(n: int) -> list[str]:
    return [f"USER_{i:04d}" for i in range(n)]


def generate_raw_logs(n_users: int = N_USERS, n_days: int = N_DAYS) -> dict[str, pd.DataFrame]:
    """Construit les tables brutes façon CERT (logon, device, http, email, file)
    plus la table 'answers' (insiders.csv) qui donne le ground truth.
    """
    rng = _rng()
    users = _user_ids(n_users)
    insiders = rng.choice(users, size=N_INSIDERS, replace=False)
    scenario_of = {
        u: SYNTHETIC_SCENARIOS[i % len(SYNTHETIC_SCENARIOS)] for i, u in enumerate(insiders)
    }
    # Chaque insider bascule en comportement anormal sur une fenêtre de jours donnée
    scenario_window = {u: (int(rng.integers(40, 70)), int(rng.integers(15, 30))) for u in insiders}

    dates = pd.date_range("2024-01-01", periods=n_days, freq="D")

    logon_rows, device_rows, http_rows, email_rows, file_rows = [], [], [], [], []
    row_id = 0

    for day_idx, day in enumerate(dates):
        for u in users:
            is_insider = u in insiders
            in_attack_window = False
            if is_insider:
                start, length = scenario_window[u]
                in_attack_window = start <= day_idx < start + length

            # --- comportement de base (normal) ---
            n_logon = rng.poisson(3)
            n_device = rng.poisson(0.3)
            n_http = rng.poisson(20)
            n_email = rng.poisson(4)
            n_file = rng.poisson(2)
            off_hours_bias = 0.05

            # --- dérive comportementale si insider en fenêtre d'attaque ---
            if in_attack_window:
                scenario = scenario_of[u]
                if scenario == "exfiltration_progressive":
                    n_file += rng.poisson(6)
                    n_device += rng.poisson(1.5)
                    off_hours_bias = 0.35
                elif scenario == "vol_identifiants":
                    n_logon += rng.poisson(4)
                    off_hours_bias = 0.5
                elif scenario == "sabotage":
                    n_file += rng.poisson(3)
                    n_http += rng.poisson(15)
                    off_hours_bias = 0.25

            for _ in range(max(n_logon, 1)):
                hour = int(rng.integers(0, 24)) if rng.random() < off_hours_bias else int(
                    rng.integers(WORKDAY_START, WORKDAY_END)
                )
                logon_rows.append(
                    {
                        "id": row_id, "date": day + pd.Timedelta(hours=hour, minutes=int(rng.integers(0, 60))),
                        "user": u, "pc": f"PC-{rng.integers(0, 50):03d}",
                        "activity": rng.choice(["Logon", "Logoff"]),
                    }
                )
                row_id += 1
            for _ in range(n_device):
                device_rows.append(
                    {"id": row_id, "date": day, "user": u, "activity": rng.choice(["Connect", "Disconnect"])}
                )
                row_id += 1
            for _ in range(n_http):
                http_rows.append({"id": row_id, "date": day, "user": u, "url": f"http://site-{rng.integers(0,200)}.example"})
                row_id += 1
            for _ in range(n_email):
                email_rows.append(
                    {"id": row_id, "date": day, "user": u, "size": int(rng.exponential(50_000)),
                     "attachments": int(rng.poisson(0.5))}
                )
                row_id += 1
            for _ in range(n_file):
                file_rows.append(
                    {"id": row_id, "date": day, "user": u,
                     "to_removable_media": bool(rng.random() < (0.4 if in_attack_window else 0.02))}
                )
                row_id += 1

    answers = pd.DataFrame(
        [{"user": u, "scenario": scenario_of[u],
          "start_day": scenario_window[u][0], "length_days": scenario_window[u][1]} for u in insiders]
    )

    return {
        "logon": pd.DataFrame(logon_rows),
        "device": pd.DataFrame(device_rows),
        "http": pd.DataFrame(http_rows),
        "email": pd.DataFrame(email_rows),
        "file": pd.DataFrame(file_rows),
        "answers": answers,
    }


def ensure_synthetic_data_on_disk(force: bool = False) -> None:
    """Écrit les CSV synthétiques dans data/r4.2/ s'ils n'existent pas déjà
    (et si aucun vrai fichier CERT n'a été déposé par l'utilisateur)."""
    marker = DATA_DIR / "logon.csv"
    if marker.exists() and not force:
        return
    tables = generate_raw_logs()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(DATA_DIR / f"{name}.csv", index=False)


if __name__ == "__main__":
    ensure_synthetic_data_on_disk(force=True)
    print(f"Données synthétiques écrites dans {DATA_DIR}")
