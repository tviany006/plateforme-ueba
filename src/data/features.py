"""
Construit les caractéristiques comportementales par utilisateur/jour
(chapitre 3 du mémoire), puis les fenêtres glissantes consommées par les modèles
séquentiels (LSTM, GRU, auto-encodeur). Les autres modèles de l'étude utilisent
directement le vecteur agrégé sur une journée.

Les 14 variables retenues (cf. src.config.N_FEATURES) couvrent les 5 sources de
logs CERT : connexions, périphériques, navigation, courriels, fichiers. Elles
sont complétées par les variables contextuelles de src/data/context_features.py.

L'étiquetage est délégué à src/data/labels.py, qui applique la définition de
l'introduction v6 (§2) à partir des observables officiels.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from urllib.parse import urlparse

from src.config import DATA_DIR, N_FEATURES, WINDOW_SIZE
from src.data.context_features import CONTEXT_FEATURE_NAMES, build_context_features
from src.data.labels import attach_labels
from src.data.loader import load_raw_logs

FEATURE_NAMES = [
    "n_logon", "n_logoff", "n_pcs_used", "ratio_off_hours_logon",
    "n_device_connect", "n_device_disconnect",
    "n_http", "n_http_distinct_domains",
    "n_email", "total_email_size", "n_attachments",
    "n_file_events", "n_file_to_removable_media",
    "n_events_total",
]
assert len(FEATURE_NAMES) == N_FEATURES, "FEATURE_NAMES doit contenir N_FEATURES variables"

OFF_HOURS = set(range(0, 8)) | set(range(18, 24))


def _domain(value: object) -> str:
    text = str(value).strip() if not pd.isna(value) else ""
    if not text:
        return ""
    candidate = text if "://" in text else f"http://{text}"
    return urlparse(candidate).netloc.lower().split(":")[0]


def _is_off_hours(ts: pd.Series) -> pd.Series:
    return ts.dt.hour.isin(OFF_HOURS)


def build_daily_features() -> pd.DataFrame:
    """Retourne une table indexée (user, date) avec les 14 variables comportementales,
    ainsi qu'une colonne `label` (1 si le jour tombe dans une fenêtre de menace
    connue pour cet utilisateur, 0 sinon — utile pour l'évaluation, jamais comme
    feature d'entrée)."""
    source_sizes = [
        (DATA_DIR / f"{name}.csv").stat().st_size
        for name in ("logon", "device", "http", "email", "file")
        if (DATA_DIR / f"{name}.csv").exists()
    ]
    from src.data.chunked_features import FEATURE_CACHE, build_or_load_cached_features

    is_large = bool(source_sizes and max(source_sizes) >= 500 * 1024 * 1024)
    has_cache_only = bool(not source_sizes and FEATURE_CACHE.exists())

    if is_large or has_cache_only:
        feats = build_or_load_cached_features()
        cached_labels = feats["label"].to_numpy(copy=True) if "label" in feats else None
        cached_scenarios = (
            feats["scenario"].to_numpy(copy=True) if "scenario" in feats else None
        )
        feats = attach_labels(feats)
        missing_context = not set(CONTEXT_FEATURE_NAMES).issubset(feats.columns)
        if missing_context:
            context = build_context_features(feats)
            if not context.empty:
                feats = feats.merge(context, on=["user", "date"], how="left")
        labels_changed = cached_labels is None or not np.array_equal(
            cached_labels, feats["label"].to_numpy()
        )
        scenarios_changed = cached_scenarios is None or not np.array_equal(
            cached_scenarios, feats["scenario"].to_numpy()
        )
        if missing_context or labels_changed or scenarios_changed:
            FEATURE_CACHE.parent.mkdir(parents=True, exist_ok=True)
            feats.to_parquet(FEATURE_CACHE, index=False)
        return feats[
            ["user", "date", "label", "scenario", *FEATURE_NAMES, *CONTEXT_FEATURE_NAMES]
        ]

    logs = load_raw_logs()
    logon, device, http, email, file_ = (
        logs["logon"], logs["device"], logs["http"], logs["email"], logs["file"]
    )

    def _daily(df: pd.DataFrame) -> pd.DataFrame:
        d = df.copy()
        d["day"] = d["date"].dt.floor("D")
        return d

    logon, device, http, email, file_ = map(_daily, (logon, device, http, email, file_))

    g_logon = logon.groupby(["user", "day"]).agg(
        n_logon=("activity", lambda s: (s == "Logon").sum()),
        n_logoff=("activity", lambda s: (s == "Logoff").sum()),
        n_pcs_used=("pc", "nunique"),
        ratio_off_hours_logon=("date", lambda s: _is_off_hours(s).mean() if len(s) else 0.0),
    )
    g_device = device.groupby(["user", "day"]).agg(
        n_device_connect=("activity", lambda s: (s == "Connect").sum()),
        n_device_disconnect=("activity", lambda s: (s == "Disconnect").sum()),
    )
    http = http.copy()
    http["domain"] = http["url"].map(_domain)
    g_http = http.groupby(["user", "day"]).agg(
        n_http=("url", "count"), n_http_distinct_domains=("domain", "nunique"),
    )
    g_email = email.groupby(["user", "day"]).agg(
        n_email=("size", "count"), total_email_size=("size", "sum"), n_attachments=("attachments", "sum"),
    )
    # In CERT r4.2 every row in file.csv represents a copy to removable media.
    # The synthetic schema exposes this information as a boolean instead.
    g_file = file_.groupby(["user", "day"]).size().to_frame("n_file_events")
    g_file["n_file_to_removable_media"] = g_file["n_file_events"]

    feats = g_logon.join([g_device, g_http, g_email, g_file], how="outer").fillna(0.0)
    feats["n_events_total"] = feats[
        ["n_logon", "n_logoff", "n_device_connect", "n_device_disconnect",
         "n_http", "n_email", "n_file_events"]
    ].sum(axis=1)
    feats = feats.reset_index().rename(columns={"day": "date"})

    feats = attach_labels(feats)
    context = build_context_features(feats)
    if not context.empty:
        feats = feats.merge(context, on=["user", "date"], how="left")
    return feats[
        ["user", "date", "label", "scenario", *FEATURE_NAMES, *CONTEXT_FEATURE_NAMES]
    ]


def build_windows(feats: pd.DataFrame | None = None, window_size: int = WINDOW_SIZE,
                   date_range: tuple | None = None,
                   feature_names: list[str] | None = None):
    """Construit les fenêtres glissantes consommées par les modèles séquentiels.

    Chaque fenêtre est une matrice (window_size, n_features) terminée par le jour
    observé. Sa cible est le label du DERNIER jour ; les jours précédents ne
    servent que de contexte, ce qui permet de relier des actions préparatoires
    étalées dans le temps au geste final (scénario 2 du r4.2).

    Important : les fenêtres sont toujours construites à partir de l'historique
    COMPLET de chaque utilisateur (`feats`), puis filtrées sur `date_range` via
    la date de FIN de fenêtre. Construire les fenêtres après avoir découpé les
    données (train/test ou walk-forward) tronquerait le contexte des jours situés
    juste après chaque frontière temporelle et biaiserait la labellisation.

    `date_range`, si fourni, est un couple (start, end) exclusif sur la fin
    (comme les bornes train/test du reste du projet) : une fenêtre est retenue
    si `start <= date_fin_fenêtre < end`.

    Un jour de menace n'importe qu'à la marge de la fenêtre : une fenêtre est
    étiquetée positive si le dernier jour de la fenêtre est marqué `label=1`.

    Retourne un dictionnaire de tableaux alignés : `X` (n, window_size,
    n_features), `y` (n,), `user` (n,), `date` (n,) et `scenario` (n,).
    """
    if feats is None:
        feats = build_daily_features()
    selected_features = feature_names or FEATURE_NAMES

    windows, labels, users, end_dates, scenarios = [], [], [], [], []
    for user, g in feats.sort_values("date").groupby("user"):
        arr = g[selected_features].to_numpy(dtype=np.float32)
        lab = g["label"].to_numpy()
        days = g["date"].to_numpy()
        scenario_column = (
            g["scenario"].to_numpy()
            if "scenario" in g.columns
            else np.zeros(len(g), dtype=int)
        )
        if len(arr) < window_size:
            continue
        for i in range(window_size - 1, len(arr)):
            windows.append(arr[i - window_size + 1: i + 1])
            labels.append(int(lab[i]))
            users.append(user)
            end_dates.append(days[i])
            scenarios.append(int(scenario_column[i]))

    X = np.stack(windows) if windows else np.empty(
        (0, window_size, len(selected_features)), dtype=np.float32
    )
    y = np.array(labels, dtype=int)
    user_arr = np.array(users)
    date_arr = np.array(end_dates)
    scenario_arr = np.array(scenarios, dtype=int)

    if date_range is not None:
        start, end = date_range
        mask = (date_arr >= np.datetime64(start)) & (date_arr < np.datetime64(end))
        X, y, user_arr, date_arr, scenario_arr = (
            X[mask], y[mask], user_arr[mask], date_arr[mask], scenario_arr[mask]
        )

    return {
        "X": X,
        "y": y,
        "user": user_arr,
        "date": date_arr,
        "scenario": scenario_arr,
    }
