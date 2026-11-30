"""Variables comportementales UEBA : écart au profil personnel, écart au groupe
de pairs, horaires propres à chaque utilisateur et contenu des activités.

Principe UEBA : une action n'est suspecte que relativement au comportement
habituel de son auteur ou de ses pairs. Toutes les références (moyennes,
médianes, horaires habituels) sont calculées sur les jours **strictement
antérieurs** au jour évalué ; les statistiques de pairs utilisent le même jour
pour les autres membres du groupe (information disponible en fin de journée),
jamais un jour futur. Les fichiers de réponses CERT ne sont jamais lus ici, et
la présence ou l'absence d'un employé dans l'annuaire LDAP n'est jamais une
variable, ni directement ni indirectement (elle trahirait les départs, donc les
initiés) : le groupe de pairs reprend le dernier rôle connu.

Les catégories de domaines web suivent celles de la littérature sur CERT
(Le et Zincir-Heywood, 2021 ; Le et al., 2020) : sites de recherche d'emploi,
de partage de fichiers en ligne et de divulgation. Elles décrivent des usages
génériques et s'appliquent à tous les utilisateurs.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DATA_DIR, RESULTS_DIR
from src.data.chunked_features import CHUNK_SIZE, parse_event_dates

UEBA_CACHE = RESULTS_DIR / "ueba_features.parquet"
# À incrémenter à chaque changement du calcul des variables : un cache écrit par
# une autre version est reconstruit automatiquement.
UEBA_VERSION = "2"   # 2 : rôle LDAP du dernier annuaire connu (21/10/2026)
UEBA_VERSION_FILE = UEBA_CACHE.with_suffix(".version")
# Version du calcul des compteurs de contenu (lecture de http.csv, email.csv et
# file.csv, plusieurs dizaines de minutes) : à incrémenter si ce calcul change.
CONTENT_VERSION = "1"

# Compteurs journaliers de base (sans les doublons retirés du benchmark).
PROFILE_COUNTERS: tuple[str, ...] = (
    "n_logon", "n_logoff", "n_pcs_used", "ratio_off_hours_logon",
    "n_device_connect", "n_device_disconnect",
    "n_http", "n_http_distinct_domains",
    "n_email", "total_email_size", "n_attachments",
    "n_file_events",
)
PROFILE_WINDOW = 30      # jours actifs précédents pour la moyenne glissante
PROFILE_MIN_DAYS = 5     # historique minimal avant de comparer

JOB_SEARCH_DOMAINS = frozenset({
    "monster.com", "careerbuilder.com", "indeed.com", "simplyhired.com",
    "jobhuntersbible.com", "job-hunt.org", "hotjobs.yahoo.com", "dice.com",
    "glassdoor.com", "jobs.com",
})
FILE_SHARING_DOMAINS = frozenset({
    "dropbox.com", "mediafire.com", "megaupload.com", "4shared.com",
    "rapidshare.com", "sendspace.com", "hotfile.com", "box.com", "box.net",
    "drive.google.com", "docs.google.com", "skydrive.live.com", "yousendit.com",
    "zshare.net", "depositfiles.com", "filesonic.com", "wetransfer.com",
})
LEAK_DOMAINS = frozenset({"wikileaks.org", "cryptome.org", "pastebin.com"})
INTERNAL_EMAIL_DOMAIN = "dtaa.com"
EXECUTABLE_EXTENSIONS = frozenset({"exe", "dll", "bat", "msi", "scr", "vbs", "ps1"})
ARCHIVE_EXTENSIONS = frozenset({"zip", "rar", "7z", "tar", "gz"})

HOURS_FEATURES: tuple[str, ...] = (
    "first_logon_hour", "last_activity_hour", "early_start_hours",
    "late_end_hours", "n_device_outside_personal_hours",
)
CONTENT_FEATURES: tuple[str, ...] = (
    "n_http_job_search", "n_http_file_sharing", "n_http_leak",
    "n_email_external", "n_email_external_attachments",
    "n_file_executable", "n_file_archive",
)


def profile_feature_names() -> list[str]:
    return [f"{c}_{suffix}" for c in PROFILE_COUNTERS for suffix in ("z30", "ratio_med")]


def peer_feature_names() -> list[str]:
    return [f"{c}_peer_dev" for c in PROFILE_COUNTERS]


def content_profile_feature_names() -> list[str]:
    return [f"{c}_z30" for c in CONTENT_FEATURES]


# ---------------------------------------------------------------------------
# Profil personnel
# ---------------------------------------------------------------------------
def build_profile_features(feats: pd.DataFrame, counters: tuple[str, ...] = PROFILE_COUNTERS) -> pd.DataFrame:
    """Écart de chaque compteur au passé de l'utilisateur.

    - `<c>_z30` : (x − moyenne) / (écart-type + 1) sur les `PROFILE_WINDOW`
      jours actifs précédents ;
    - `<c>_ratio_med` : x / (médiane de tout l'historique antérieur + 1).
    Les deux valent 0 tant que l'utilisateur a moins de `PROFILE_MIN_DAYS`
    jours d'historique.
    """
    frame = feats.sort_values(["user", "date"])[["user", "date", *counters]].copy()
    previous = frame.groupby("user", sort=False)[list(counters)].shift(1)
    previous["user"] = frame["user"]
    grouped = previous.groupby("user", sort=False)
    mean = grouped[list(counters)].rolling(PROFILE_WINDOW, min_periods=PROFILE_MIN_DAYS).mean()
    std = grouped[list(counters)].rolling(PROFILE_WINDOW, min_periods=PROFILE_MIN_DAYS).std()
    median = grouped[list(counters)].expanding(min_periods=PROFILE_MIN_DAYS).median()
    for stats in (mean, std, median):
        stats.index = stats.index.droplevel(0)
    out = frame[["user", "date"]].copy()
    for c in counters:
        out[f"{c}_z30"] = ((frame[c] - mean[c]) / (std[c].fillna(0) + 1.0)).fillna(0.0)
        out[f"{c}_ratio_med"] = (frame[c] / (median[c] + 1.0)).fillna(0.0)
    return out


# ---------------------------------------------------------------------------
# Groupes de pairs (LDAP)
# ---------------------------------------------------------------------------
def load_ldap_roles(ldap_dir: Path | None = None) -> pd.DataFrame:
    """Rôle et service de chaque employé, mois par mois (fichiers LDAP/AAAA-MM.csv)."""
    ldap_dir = ldap_dir or DATA_DIR / "LDAP"
    frames = []
    for path in sorted(ldap_dir.glob("*.csv")):
        month = pd.Period(path.stem, freq="M")
        frame = pd.read_csv(path, usecols=["user_id", "role", "department"])
        frame["month"] = month
        frames.append(frame.rename(columns={"user_id": "user"}))
    if not frames:
        return pd.DataFrame(columns=["user", "role", "department", "month"])
    return pd.concat(frames, ignore_index=True)


def build_peer_features(
    feats: pd.DataFrame,
    roles: pd.DataFrame,
    counters: tuple[str, ...] = PROFILE_COUNTERS,
) -> pd.DataFrame:
    """Écart de chaque compteur à la médiane des pairs (même rôle, même jour),
    normalisé par l'écart interquartile du groupe : (x − médiane) / (IQR + 1).

    Le rôle est celui du dernier annuaire mensuel, jusqu'au mois courant
    inclus, où l'utilisateur figure. L'annuaire d'un mois omet les personnes qui
    partent pendant ce mois : prendre le rôle du seul mois courant laisserait ces
    journées sans groupe, et un écart nul sur toutes les variables de pairs
    trahirait le départ, donc les initiés (correctif du 21/10/2026). Un
    utilisateur qui ne figure dans aucun annuaire antérieur reçoit un écart nul.
    """
    frame = feats[["user", "date", *counters]].copy()
    frame["month_ord"] = pd.to_datetime(frame["date"]).dt.to_period("M").map(lambda p: p.ordinal)
    known_roles = roles.dropna(subset=["role"]).copy()
    known_roles["month_ord"] = known_roles["month"].map(lambda p: p.ordinal)
    frame["_row"] = np.arange(len(frame))
    frame = pd.merge_asof(
        frame.sort_values("month_ord"),
        known_roles[["user", "month_ord", "role"]].sort_values("month_ord"),
        on="month_ord", by="user", direction="backward",
    ).sort_values("_row").reset_index(drop=True)
    out = frame[["user", "date"]].copy()
    known = frame["role"].notna()
    grouped = frame[known].groupby(["date", "role"])[list(counters)]
    median = grouped.transform("median")
    iqr = grouped.transform(lambda s: s.quantile(0.75) - s.quantile(0.25))
    for c in counters:
        out[f"{c}_peer_dev"] = 0.0
        out.loc[known, f"{c}_peer_dev"] = (
            (frame.loc[known, c] - median[c]) / (iqr[c] + 1.0)
        ).to_numpy()
    return out


# ---------------------------------------------------------------------------
# Horaires personnels
# ---------------------------------------------------------------------------
def _hour(ts: pd.Series) -> pd.Series:
    return ts.dt.hour + ts.dt.minute / 60.0


def daily_hours_from_events(logon: pd.DataFrame) -> pd.DataFrame:
    """Première connexion et dernière activité (heure décimale) par jour."""
    events = logon.dropna(subset=["date", "user"]).copy()
    events["day"] = events["date"].dt.floor("D")
    events["hour"] = _hour(events["date"])
    daily = events.groupby(["user", "day"])["hour"].agg(
        first_logon_hour="min", last_activity_hour="max"
    )
    return daily.reset_index().rename(columns={"day": "date"})


def build_hours_features(daily_hours: pd.DataFrame, device: pd.DataFrame) -> pd.DataFrame:
    """Écarts aux horaires habituels de l'utilisateur.

    La référence est la médiane, sur les jours antérieurs, de l'heure de première
    connexion et de dernière activité. `early_start_hours` et `late_end_hours`
    mesurent le dépassement de ces horaires ; `n_device_outside_personal_hours`
    compte les branchements de périphérique hors de cette plage personnelle.
    """
    frame = daily_hours.sort_values(["user", "date"]).copy()
    grouped = frame.groupby("user", sort=False)
    usual_start = grouped["first_logon_hour"].transform(
        lambda s: s.shift(1).expanding(min_periods=PROFILE_MIN_DAYS).median()
    )
    usual_end = grouped["last_activity_hour"].transform(
        lambda s: s.shift(1).expanding(min_periods=PROFILE_MIN_DAYS).median()
    )
    frame["early_start_hours"] = (usual_start - frame["first_logon_hour"]).clip(lower=0).fillna(0.0)
    frame["late_end_hours"] = (frame["last_activity_hour"] - usual_end).clip(lower=0).fillna(0.0)
    frame["usual_start"], frame["usual_end"] = usual_start, usual_end

    connects = device[device["activity"] == "Connect"].dropna(subset=["date", "user"]).copy()
    connects["day"] = connects["date"].dt.floor("D")
    connects["hour"] = _hour(connects["date"])
    connects = connects.merge(
        frame[["user", "date", "usual_start", "usual_end"]].rename(columns={"date": "day"}),
        on=["user", "day"], how="left",
    )
    outside = (connects["hour"] < connects["usual_start"]) | (connects["hour"] > connects["usual_end"])
    counts = (
        connects[outside.fillna(False)]
        .groupby(["user", "day"]).size()
        .rename("n_device_outside_personal_hours").reset_index()
        .rename(columns={"day": "date"})
    )
    frame = frame.merge(counts, on=["user", "date"], how="left")
    frame["n_device_outside_personal_hours"] = frame["n_device_outside_personal_hours"].fillna(0.0)
    return frame[["user", "date", *HOURS_FEATURES]]


def read_hours_features(data_dir: Path | None = None) -> pd.DataFrame:
    data_dir = data_dir or DATA_DIR
    logon = pd.read_csv(data_dir / "logon.csv", usecols=["date", "user"])
    logon["date"] = parse_event_dates(logon["date"], "logon.csv")
    device = pd.read_csv(data_dir / "device.csv", usecols=["date", "user", "activity"])
    device["date"] = parse_event_dates(device["date"], "device.csv")
    return build_hours_features(daily_hours_from_events(logon), device)


# ---------------------------------------------------------------------------
# Contenu
# ---------------------------------------------------------------------------
def domain_of(urls: pd.Series) -> pd.Series:
    return (
        urls.astype(str).str.extract(r"^(?:https?://)?([^/:?#]+)", expand=False)
        .str.lower().str.replace(r"^www\.", "", regex=True)
    )


def _daily_counts(frame: pd.DataFrame, flags: dict[str, pd.Series]) -> pd.DataFrame:
    data = pd.DataFrame({"user": frame["user"], "date": frame["date"].dt.floor("D")})
    for name, flag in flags.items():
        data[name] = flag.astype(np.int64).to_numpy()
    return data.groupby(["user", "date"], sort=False)[list(flags)].sum()


def http_content_counts(chunk: pd.DataFrame) -> pd.DataFrame:
    domains = domain_of(chunk["url"])
    return _daily_counts(chunk, {
        # Contrôle : nombre total de lignes http, à comparer à n_http du cache.
        "n_http_rows": pd.Series(True, index=chunk.index),
        "n_http_job_search": domains.isin(JOB_SEARCH_DOMAINS),
        "n_http_file_sharing": domains.isin(FILE_SHARING_DOMAINS),
        "n_http_leak": domains.isin(LEAK_DOMAINS),
    })


def email_content_counts(chunk: pd.DataFrame) -> pd.DataFrame:
    recipients = (
        chunk[["to", "cc", "bcc"]].fillna("").astype(str).agg(";".join, axis=1).str.lower()
    )
    addresses = recipients.str.findall(r"@([a-z0-9.\-]+)")
    external = addresses.map(lambda found: any(d != INTERNAL_EMAIL_DOMAIN for d in found))
    with_attachment = pd.to_numeric(chunk["attachments"], errors="coerce").fillna(0) > 0
    return _daily_counts(chunk, {
        "n_email_external": external,
        "n_email_external_attachments": external & with_attachment,
    })


def file_content_counts(chunk: pd.DataFrame) -> pd.DataFrame:
    extension = chunk["filename"].astype(str).str.rsplit(".", n=1).str[-1].str.lower()
    return _daily_counts(chunk, {
        "n_file_executable": extension.isin(EXECUTABLE_EXTENSIONS),
        "n_file_archive": extension.isin(ARCHIVE_EXTENSIONS),
    })


def read_content_features(data_dir: Path | None = None, chunk_size: int = 2 * CHUNK_SIZE) -> pd.DataFrame:
    """Lit http.csv, email.csv et file.csv par morceaux (http.csv : 14 Go)."""
    data_dir = data_dir or DATA_DIR
    sources = (
        ("http.csv", ["date", "user", "url"], http_content_counts),
        ("email.csv", ["date", "user", "to", "cc", "bcc", "attachments"], email_content_counts),
        ("file.csv", ["date", "user", "filename"], file_content_counts),
    )
    parts = []
    for filename, columns, counter in sources:
        partials = []
        for chunk in pd.read_csv(data_dir / filename, usecols=columns, chunksize=chunk_size):
            chunk["date"] = parse_event_dates(chunk["date"], filename)
            chunk = chunk.dropna(subset=["date", "user"])
            partials.append(counter(chunk))
        parts.append(pd.concat(partials).groupby(level=[0, 1]).sum())
    content = pd.concat(parts, axis=1).fillna(0.0).reset_index()
    return content[["user", "date", *CONTENT_FEATURES, "n_http_rows"]]


# ---------------------------------------------------------------------------
# Assemblage
# ---------------------------------------------------------------------------
def ueba_cache_is_current() -> bool:
    return (
        UEBA_CACHE.exists() and UEBA_VERSION_FILE.exists()
        and UEBA_VERSION_FILE.read_text(encoding="utf-8").strip() == UEBA_VERSION
    )


def build_ueba_features(
    feats: pd.DataFrame, force: bool = False, force_content: bool = False
) -> pd.DataFrame:
    """Assemble toutes les variables UEBA par (user, date) et les met en cache.

    Le cache n'est réutilisé que s'il a été écrit par la version courante du
    calcul (`UEBA_VERSION`) ; `force` le reconstruit dans tous les cas. Le
    contenu (lecture de http.csv, 14 Go) est la partie coûteuse : il est mis en
    cache dans `results/ueba_content.parquet` et n'est relu que si
    `force_content` est vrai.
    """
    if ueba_cache_is_current() and not force:
        return pd.read_parquet(UEBA_CACHE)

    content_cache = RESULTS_DIR / "ueba_content.parquet"
    content_version = content_cache.with_suffix(".version")
    content_current = (
        content_cache.exists() and content_version.exists()
        and content_version.read_text(encoding="utf-8").strip() == CONTENT_VERSION
    )
    if content_current and not force_content:
        content = pd.read_parquet(content_cache)
    else:
        content = read_content_features()
        content.to_parquet(content_cache, index=False)
        content_version.write_text(CONTENT_VERSION, encoding="utf-8")

    keys = feats[["user", "date"]].copy()
    hours = read_hours_features()
    merged = keys.merge(hours, on=["user", "date"], how="left")
    merged = merged.merge(content[["user", "date", *CONTENT_FEATURES]], on=["user", "date"], how="left")
    # Limite connue, conservée pour ne pas modifier les résultats du mémoire : une
    # journée sans connexion reçoit 0 (minuit) comme heure de première connexion et
    # de dernière activité, au lieu d'une valeur manquante (58 journées concernées).
    # Corriger ce point impose d'incrémenter UEBA_VERSION et de relancer run_all.
    merged[[*HOURS_FEATURES, *CONTENT_FEATURES]] = merged[[*HOURS_FEATURES, *CONTENT_FEATURES]].fillna(0.0)

    profile = build_profile_features(feats)
    content_profile = build_profile_features(merged, counters=CONTENT_FEATURES)[
        ["user", "date", *content_profile_feature_names()]
    ]
    peers = build_peer_features(feats, load_ldap_roles())
    for extra in (profile, content_profile, peers):
        merged = merged.merge(extra, on=["user", "date"], how="left")
    merged.to_parquet(UEBA_CACHE, index=False)
    UEBA_VERSION_FILE.write_text(UEBA_VERSION, encoding="utf-8")
    return merged
