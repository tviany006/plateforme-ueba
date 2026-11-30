"""Agrégation mémoire sobre des journaux CERT volumineux."""
from __future__ import annotations

import warnings
from collections import defaultdict
from typing import Callable

import pandas as pd
from urllib.parse import urlparse

from src.config import DATA_DIR, RESULTS_DIR

CHUNK_SIZE = 250_000
FEATURE_CACHE = RESULTS_DIR / "daily_features_cert.parquet"
# Format des horodatages CERT (mois/jour/année). Le fixer évite toute inversion
# jour/mois et l'inférence de format, coûteuse sur les 28 M de lignes de http.csv.
CERT_DATE_FORMAT = "%m/%d/%Y %H:%M:%S"


def parse_event_dates(values: pd.Series, source: str = "") -> pd.Series:
    """Convertit des horodatages CERT ; les lignes au format ISO 8601 (jeu
    synthétique, CSV réécrits par pandas) sont lues dans un second temps.

    Toute valeur illisible devient NaT et fait l'objet d'un avertissement :
    une ligne ne disparaît jamais silencieusement du calcul des variables.
    """
    parsed = pd.to_datetime(values, format=CERT_DATE_FORMAT, errors="coerce")
    retry = parsed.isna() & values.notna()
    if retry.any():
        parsed = parsed.where(
            ~retry, pd.to_datetime(values.where(retry), format="ISO8601", errors="coerce")
        )
        unreadable = int((parsed.isna() & values.notna()).sum())
        if unreadable:
            warnings.warn(
                f"{unreadable} horodatage(s) illisible(s) ignoré(s) dans {source or 'la source'}.",
                stacklevel=2,
            )
    return parsed


def _domain(value: object) -> str:
    text = str(value).strip() if not pd.isna(value) else ""
    if not text:
        return ""
    candidate = text if "://" in text else f"http://{text}"
    return urlparse(candidate).netloc.lower().split(":")[0]


def _aggregate_source(
    name: str,
    columns: list[str],
    update: Callable[[dict, pd.DataFrame], None],
) -> dict[tuple[str, pd.Timestamp], dict]:
    path = DATA_DIR / f"{name}.csv"
    states: dict[tuple[str, pd.Timestamp], dict] = defaultdict(dict)
    if not path.exists():
        return states
    for chunk in pd.read_csv(path, usecols=columns, chunksize=CHUNK_SIZE):
        chunk["date"] = parse_event_dates(chunk["date"], f"{name}.csv")
        chunk = chunk.dropna(subset=["date", "user"]).copy()
        chunk["day"] = chunk["date"].dt.floor("D")
        grouped = chunk.groupby(["user", "day"], sort=False)
        for key, frame in grouped:
            state = states[key]
            update(state, frame)
    return states


def _add(state: dict, key: str, value: float) -> None:
    state[key] = state.get(key, 0.0) + float(value)


def _merge_states(states: dict[tuple[str, pd.Timestamp], dict]) -> pd.DataFrame:
    rows = []
    for (user, day), values in states.items():
        row = {"user": user, "date": day}
        row.update(values)
        rows.append(row)
    if not rows:
        return pd.DataFrame(columns=["user", "date"])
    return pd.DataFrame(rows)


def _logon_update(state: dict, frame: pd.DataFrame) -> None:
    _add(state, "n_logon", (frame["activity"] == "Logon").sum())
    _add(state, "n_logoff", (frame["activity"] == "Logoff").sum())
    state.setdefault("pcs", set()).update(frame["pc"].dropna().astype(str))
    _add(state, "off_hours", int(frame["date"].dt.hour.isin(set(range(0, 8)) | set(range(18, 24))).sum()))
    _add(state, "logon_rows", len(frame))


def _device_update(state: dict, frame: pd.DataFrame) -> None:
    _add(state, "n_device_connect", (frame["activity"] == "Connect").sum())
    _add(state, "n_device_disconnect", (frame["activity"] == "Disconnect").sum())


def _http_update(state: dict, frame: pd.DataFrame) -> None:
    _add(state, "n_http", len(frame))
    state.setdefault("domains", set()).update(
        domain for domain in frame["url"].map(_domain) if domain
    )


def _email_update(state: dict, frame: pd.DataFrame) -> None:
    _add(state, "n_email", len(frame))
    _add(state, "total_email_size", pd.to_numeric(frame["size"], errors="coerce").fillna(0).sum())
    _add(state, "n_attachments", pd.to_numeric(frame["attachments"], errors="coerce").fillna(0).sum())


def _file_update(state: dict, frame: pd.DataFrame) -> None:
    count = len(frame)
    _add(state, "n_file_events", count)
    _add(state, "n_file_to_removable_media", count)


def _finalize(states: dict[tuple[str, pd.Timestamp], dict]) -> pd.DataFrame:
    frame = _merge_states(states)
    if frame.empty or len(frame) == 0:
        return pd.DataFrame(columns=["user", "date"])
    if "pcs" in frame:
        frame["n_pcs_used"] = frame.pop("pcs").map(
            lambda value: len(value) if isinstance(value, set) else 0
        )
    if "off_hours" in frame:
        logon_rows = frame.pop("logon_rows").fillna(0).clip(lower=1)
        frame["ratio_off_hours_logon"] = frame.pop("off_hours").fillna(0) / logon_rows
    if "domains" in frame:
        frame["n_http_distinct_domains"] = frame.pop("domains").map(
            lambda value: len(value) if isinstance(value, set) else 0
        )
    return frame.fillna(0.0)


def build_daily_features_chunked() -> pd.DataFrame:
    """Agrège les cinq sources CERT sans charger un CSV complet en mémoire."""
    sources = [
        ("logon", ["date", "user", "pc", "activity"], _logon_update),
        ("device", ["date", "user", "activity"], _device_update),
        ("http", ["date", "user", "url"], _http_update),
        ("email", ["date", "user", "size", "attachments"], _email_update),
        ("file", ["date", "user"], _file_update),
    ]
    required_defaults = {
        "n_logon": 0.0,
        "n_logoff": 0.0,
        "n_pcs_used": 0.0,
        "ratio_off_hours_logon": 0.0,
        "n_device_connect": 0.0,
        "n_device_disconnect": 0.0,
        "n_http": 0.0,
        "n_http_distinct_domains": 0.0,
        "n_email": 0.0,
        "total_email_size": 0.0,
        "n_attachments": 0.0,
        "n_file_events": 0.0,
        "n_file_to_removable_media": 0.0,
    }

    aggregates = []
    for name, columns, update in sources:
        states = _aggregate_source(name, columns, update)
        df_fin = _finalize(states)
        if not df_fin.empty and len(df_fin) > 0:
            aggregates.append(df_fin.set_index(["user", "date"]))

    if not aggregates:
        return pd.DataFrame(columns=["user", "date", *required_defaults.keys(), "n_events_total"])

    features = aggregates[0].join(aggregates[1:], how="outer").fillna(0.0).reset_index()
    for column, default in required_defaults.items():
        if column not in features:
            features[column] = default
    features["n_events_total"] = features[
        [
            "n_logon",
            "n_logoff",
            "n_device_connect",
            "n_device_disconnect",
            "n_http",
            "n_email",
            "n_file_events",
        ]
    ].sum(axis=1)
    return features


def build_or_load_cached_features() -> pd.DataFrame:
    """Utilise le cache Parquet s'il est valide et plus récent que les sources disponibles."""
    source_paths = [DATA_DIR / f"{name}.csv" for name in ("logon", "device", "http", "email", "file")]
    existing_sources = [path for path in source_paths if path.exists()]

    if FEATURE_CACHE.exists():
        if not existing_sources:
            # Aucune source CSV brute sur le disque : on exploite le cache Parquet pré-calculé
            return pd.read_parquet(FEATURE_CACHE)
        newest_source = max(path.stat().st_mtime for path in existing_sources)
        if FEATURE_CACHE.stat().st_mtime >= newest_source:
            return pd.read_parquet(FEATURE_CACHE)

    if not existing_sources:
        raise FileNotFoundError(
            f"Impossible de charger ou construire les caractéristiques : "
            f"aucun fichier CSV dans {DATA_DIR} et aucun cache Parquet à l'emplacement {FEATURE_CACHE}."
        )

    features = build_daily_features_chunked()
    FEATURE_CACHE.parent.mkdir(parents=True, exist_ok=True)
    features.to_parquet(FEATURE_CACHE, index=False)
    return features
