"""Features contextuelles utiles pour l'explication des alertes UEBA.

Ces variables n'entrent pas dans la définition des 14 features de base du modèle,
mais elles enrichissent l'analyse en mettant en évidence des changements de
comportement atypiques : nouveaux postes, nouveaux domaines, nouveaux
destinataires, nouvelles extensions de fichiers, et déviation par rapport au profil
personnel de l'utilisateur.
"""
from __future__ import annotations

from urllib.parse import urlparse

import numpy as np
import pandas as pd

from src.config import DATA_DIR
from src.data.chunked_features import CHUNK_SIZE, parse_event_dates

INTERNAL_EMAIL_DOMAINS = frozenset({"dtaa.com"})

# `new_external_recipient_ratio` est identique à `new_recipient_ratio` sur CERT r4.2
# (le seul domaine interne, dtaa.com, est connu dès le premier jour). Elle reste
# calculée pour ne pas modifier le cache de la table jour-utilisateur, mais elle
# est exclue de tous les jeux de variables (REDUNDANT_FEATURES, src/data/feature_sets.py).
CONTEXT_FEATURE_NAMES = [
    "new_pc_ratio",
    "new_domain_ratio",
    "new_recipient_ratio",
    "new_external_recipient_ratio",
    "new_file_ext_ratio",
    "off_hours_excess_ratio",
]


def _parse_domain(value: object) -> str:
    text = str(value).strip() if not pd.isna(value) else ""
    if not text:
        return ""
    candidate = text if "://" in text else f"http://{text}"
    try:
        return urlparse(candidate).netloc.lower().split(":")[0]
    except Exception:
        return ""


def _recipient_domains(value: object) -> set[str]:
    if pd.isna(value):
        return set()
    tokens = str(value).replace(";", ",").split(",")
    domains: set[str] = set()
    for token in tokens:
        item = token.strip()
        if not item or "@" not in item:
            continue
        domain = item.rsplit("@", 1)[1].strip().lower()
        if domain:
            domains.add(domain)
    return domains


def _file_extension(filename: object) -> str:
    if pd.isna(filename):
        return ""
    name = str(filename).strip()
    if not name:
        return ""
    return name.rsplit(".", 1)[-1].lower() if "." in name else ""


def _scale_ratio(current: float, history: list[float]) -> float:
    if not history:
        return float(min(max(current, 0.0), 1.0))
    baseline = float(np.median(history)) if len(history) > 0 else 0.0
    if baseline <= 0:
        return float(min(max(current, 0.0), 1.0))
    return float(max(current - baseline, 0.0) / (baseline + 1e-9))


def _read_context_indexes() -> tuple[
    dict[tuple[str, pd.Timestamp], set[str]],
    dict[tuple[str, pd.Timestamp], set[str]],
    dict[tuple[str, pd.Timestamp], set[str]],
    dict[tuple[str, pd.Timestamp], set[str]],
]:
    """Construit les ensembles journaliers sans charger les gros CSV en mémoire."""
    logon_day_pc: dict[tuple[str, pd.Timestamp], set[str]] = {}
    http_day_domains: dict[tuple[str, pd.Timestamp], set[str]] = {}
    email_day_domains: dict[tuple[str, pd.Timestamp], set[str]] = {}
    file_day_exts: dict[tuple[str, pd.Timestamp], set[str]] = {}

    def add_values(target: dict, grouped) -> None:
        for key, values in grouped:
            target.setdefault((str(key[0]), pd.Timestamp(key[1])), set()).update(values)

    path = DATA_DIR / "logon.csv"
    for chunk in pd.read_csv(path, usecols=["date", "user", "pc"], chunksize=CHUNK_SIZE):
        chunk["date"] = parse_event_dates(chunk["date"], path.name)
        chunk = chunk.dropna(subset=["date", "user", "pc"])
        chunk["day"] = chunk["date"].dt.floor("D")
        grouped = chunk.groupby(["user", "day"])["pc"].agg(
            lambda values: {str(value).strip() for value in values if str(value).strip()}
        )
        add_values(logon_day_pc, grouped.items())

    path = DATA_DIR / "http.csv"
    for chunk in pd.read_csv(path, usecols=["date", "user", "url"], chunksize=CHUNK_SIZE):
        chunk["date"] = parse_event_dates(chunk["date"], path.name)
        chunk = chunk.dropna(subset=["date", "user", "url"])
        chunk["day"] = chunk["date"].dt.floor("D")
        grouped = chunk.groupby(["user", "day"])["url"].agg(
            lambda values: {domain for domain in (_parse_domain(value) for value in values) if domain}
        )
        add_values(http_day_domains, grouped.items())

    path = DATA_DIR / "email.csv"
    email_columns = ["date", "user", "to", "cc", "bcc"]
    for chunk in pd.read_csv(path, usecols=email_columns, chunksize=CHUNK_SIZE):
        chunk["date"] = parse_event_dates(chunk["date"], path.name)
        chunk = chunk.dropna(subset=["date", "user"])
        chunk["day"] = chunk["date"].dt.floor("D")
        for (user, day), frame in chunk.groupby(["user", "day"]):
            domains = email_day_domains.setdefault((str(user), pd.Timestamp(day)), set())
            for column in ("to", "cc", "bcc"):
                domains.update(
                    domain
                    for value in frame[column].dropna()
                    for domain in _recipient_domains(value)
                )

    path = DATA_DIR / "file.csv"
    for chunk in pd.read_csv(path, usecols=["date", "user", "filename"], chunksize=CHUNK_SIZE):
        chunk["date"] = parse_event_dates(chunk["date"], path.name)
        chunk = chunk.dropna(subset=["date", "user", "filename"])
        chunk["day"] = chunk["date"].dt.floor("D")
        grouped = chunk.groupby(["user", "day"])["filename"].agg(
            lambda values: {extension for extension in (_file_extension(value) for value in values) if extension}
        )
        add_values(file_day_exts, grouped.items())

    return logon_day_pc, http_day_domains, email_day_domains, file_day_exts


def build_context_features(feats: pd.DataFrame | None = None) -> pd.DataFrame:
    """Calcule des indicateurs contextuels par (user, date).

    Les valeurs sont comparées à l'historique personnel du même utilisateur pour
    mesurer ce qui est nouveau par rapport à ses habitudes habituelles.
    """
    if feats is None:
        from src.data.features import build_daily_features

        feats = build_daily_features()

    logon_day_pc, http_day_domains, email_day_domains, file_day_exts = _read_context_indexes()

    daily_rows: list[dict] = []
    for user, user_rows in feats.sort_values("date").groupby("user", sort=False):
        historical_pc: set[str] = set()
        historical_domains: set[str] = set()
        historical_recipient_domains: set[str] = set()
        historical_file_exts: set[str] = set()
        historical_off_hours: list[float] = []

        for _, row in user_rows.iterrows():
            day = pd.Timestamp(row["date"]).floor("D")
            key = (str(user), day)

            pc_today = logon_day_pc.get(key, set())
            domains_today = http_day_domains.get(key, set())
            recipient_domains_today = email_day_domains.get(key, set())
            file_exts_today = file_day_exts.get(key, set())

            current_pc_ratio = len(pc_today - historical_pc) / max(len(pc_today), 1)
            current_domain_ratio = len(domains_today - historical_domains) / max(len(domains_today), 1)
            current_recipient_ratio = len(recipient_domains_today - historical_recipient_domains) / max(
                len(recipient_domains_today), 1
            )
            external_domains_today = {
                domain for domain in recipient_domains_today
                if domain not in INTERNAL_EMAIL_DOMAINS
            }
            historical_external_domains = {
                domain for domain in historical_recipient_domains
                if domain not in INTERNAL_EMAIL_DOMAINS
            }
            current_external_recipient_ratio = len(
                external_domains_today - historical_external_domains
            ) / max(len(external_domains_today), 1)
            current_file_ext_ratio = len(file_exts_today - historical_file_exts) / max(len(file_exts_today), 1)
            previous_off_hours = float(row.get("ratio_off_hours_logon", 0.0))
            off_hours_excess = _scale_ratio(previous_off_hours, historical_off_hours)

            daily_rows.append(
                {
                    "user": str(user),
                    "date": day,
                    "new_pc_ratio": float(np.clip(current_pc_ratio, 0.0, 1.0)),
                    "new_domain_ratio": float(np.clip(current_domain_ratio, 0.0, 1.0)),
                    "new_recipient_ratio": float(np.clip(current_recipient_ratio, 0.0, 1.0)),
                    "new_external_recipient_ratio": float(
                        np.clip(current_external_recipient_ratio, 0.0, 1.0)
                    ),
                    "new_file_ext_ratio": float(np.clip(current_file_ext_ratio, 0.0, 1.0)),
                    "off_hours_excess_ratio": float(np.clip(off_hours_excess, 0.0, 1.0)),
                }
            )

            historical_pc |= pc_today
            historical_domains |= domains_today
            historical_recipient_domains |= recipient_domains_today
            historical_file_exts |= file_exts_today
            historical_off_hours.append(previous_off_hours)

    if not daily_rows:
        return pd.DataFrame(columns=["user", "date", *CONTEXT_FEATURE_NAMES])

    out = pd.DataFrame(daily_rows)
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    return out[["user", "date", *CONTEXT_FEATURE_NAMES]].copy()
