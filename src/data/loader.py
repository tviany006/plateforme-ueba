"""
Lecture des journaux bruts CERT r4.2.

Si les vrais fichiers CERT (logon.csv, device.csv, http.csv, email.csv, file.csv,
answers/insiders.csv) sont présents dans data/r4.2/, ils sont utilisés tels quels.
Le jeu synthétique de même forme (cf. synthetic.py) n'est généré que sur demande
explicite (variable d'environnement UEBA_ALLOW_SYNTHETIC=1) : sans cela, des
données manquantes provoquent une erreur, afin qu'aucun résultat ni écran de
l'application ne présente des données synthétiques comme des données CERT.
"""
from __future__ import annotations

import os
from functools import lru_cache

import pandas as pd

from src.config import DATA_DIR, RESULTS_DIR
from src.data.chunked_features import CERT_DATE_FORMAT, parse_event_dates
from src.data.synthetic import ensure_synthetic_data_on_disk

RAW_TABLES = ["logon", "device", "http", "email", "file", "answers"]
EVENT_TABLES = RAW_TABLES[:-1]
EMPTY_ANSWERS_COLUMNS = ["user", "scenario", "start_day", "length_days"]
PSYCHOMETRIC_COLUMNS = ["employee_name", "user_id", "O", "C", "E", "A", "N"]
OFFICIAL_ANSWERS_COLUMNS = ["dataset", "scenario", "details", "user", "start", "end"]
CHUNK_SIZE = 250_000
LARGE_FILE_THRESHOLD_BYTES = 500 * 1024 * 1024  # 500 Mo


def synthetic_allowed() -> bool:
    """Le jeu synthétique n'est utilisé que si UEBA_ALLOW_SYNTHETIC=1."""
    return os.environ.get("UEBA_ALLOW_SYNTHETIC", "").strip() == "1"


def _missing_data_error(missing: str) -> FileNotFoundError:
    return FileNotFoundError(
        f"Données CERT r4.2 introuvables dans {DATA_DIR} ({missing}). Déposez les "
        "fichiers officiels, ou définissez UEBA_ALLOW_SYNTHETIC=1 pour travailler "
        "explicitement sur le jeu synthétique de démonstration."
    )


def is_large_dataset() -> bool:
    """Indique si l'un des fichiers de données dépasse le seuil critique (500 Mo)."""
    return any(
        (DATA_DIR / f"{name}.csv").exists()
        and (DATA_DIR / f"{name}.csv").stat().st_size >= LARGE_FILE_THRESHOLD_BYTES
        for name in EVENT_TABLES
    )


def official_answers_path():
    """Retourne le fichier officiel CERT lorsqu'il a été extrait dans le projet."""
    path = DATA_DIR / "answers" / "insiders.csv"
    return path if path.exists() else None


def answers_available() -> bool:
    """Indique si une vérité terrain CERT est disponible."""
    return official_answers_path() is not None or (DATA_DIR / "answers.csv").exists()


def load_ground_truth() -> pd.DataFrame:
    """Charge les labels officiels CERT ou le format interne de compatibilité.

    Le fichier officiel `answers/insiders.csv` contient des dates `start`/`end`.
    Le fichier interne `answers.csv` contient des offsets `start_day`/`length_days`
    utilisés uniquement par les données synthétiques et les anciens scripts.
    """
    official_path = official_answers_path()
    if official_path is not None:
        frame = pd.read_csv(official_path)
        missing = sorted(set(OFFICIAL_ANSWERS_COLUMNS) - set(frame.columns))
        if missing:
            raise ValueError(
                f"Colonnes manquantes dans {official_path.name}: {', '.join(missing)}"
            )
        frame = frame[frame["dataset"].astype(str).eq("4.2")].copy()
        frame["start"] = pd.to_datetime(frame["start"], format=CERT_DATE_FORMAT, errors="coerce")
        frame["end"] = pd.to_datetime(frame["end"], format=CERT_DATE_FORMAT, errors="coerce")
        return frame.dropna(subset=["user", "start", "end"])

    path = DATA_DIR / "answers.csv"
    if not path.exists():
        return pd.DataFrame(columns=EMPTY_ANSWERS_COLUMNS)
    return pd.read_csv(path)


@lru_cache(maxsize=1)
def load_raw_logs() -> dict[str, pd.DataFrame]:
    """Charge les 5 tables d'événements + la table de compatibilité answers.

    Protégé contre le dépassement mémoire si des fichiers volumineux (ex: http.csv 14 Go)
    sont présents. Pour les gros volumes, utiliser build_daily_features().
    """
    if is_large_dataset():
        raise MemoryError(
            f"Les journaux CERT dans {DATA_DIR} dépassent le seuil de sécurité en mémoire (500 Mo). "
            "Ne chargez pas load_raw_logs() directement ; utilisez build_daily_features() "
            "ou l'agrégation par morceaux (chunked_features.py)."
        )

    # Le jeu synthétique n'est écrit que sur demande explicite, et jamais
    # lorsqu'une archive CERT officielle est déjà installée.
    if official_answers_path() is None and synthetic_allowed():
        ensure_synthetic_data_on_disk(force=False)

    missing_events = [
        name for name in EVENT_TABLES if not (DATA_DIR / f"{name}.csv").exists()
    ]
    if missing_events:
        missing = ", ".join(f"{name}.csv" for name in missing_events)
        raise _missing_data_error(missing)

    tables: dict[str, pd.DataFrame] = {}
    for name in EVENT_TABLES:
        path = DATA_DIR / f"{name}.csv"
        df = pd.read_csv(path)
        if "date" in df.columns:
            df["date"] = parse_event_dates(df["date"], path.name)
        tables[name] = df
    tables["answers"] = load_ground_truth()
    return tables


@lru_cache(maxsize=1)
def list_users() -> list[str]:
    """Retourne la liste triée des identifiants utilisateurs de manière sobre en mémoire.

    Priorité 1 : Cache Parquet pré-calculé (millisecondes, <1 Mo RAM).
    Priorité 2 : Lecture ciblée de la seule colonne 'user' de logon.csv.
    Priorité 3 : Fallback synthétique si aucun fichier n'existe.
    """
    # 1. Cache Parquet
    cache_path = RESULTS_DIR / "daily_features_cert.parquet"
    if cache_path.exists():
        try:
            users_series = pd.read_parquet(cache_path, columns=["user"])["user"]
            users = users_series.dropna().astype(str).unique()
            if len(users) > 0:
                return sorted(users.tolist())
        except Exception:
            pass

    # 2. Lecture optimisée de la colonne 'user' dans logon.csv uniquement
    logon_path = DATA_DIR / "logon.csv"
    if logon_path.exists():
        try:
            users = pd.read_csv(logon_path, usecols=["user"])["user"].dropna().astype(str).unique()
            if len(users) > 0:
                return sorted(users.tolist())
        except Exception:
            pass

    # 3. Jeu synthétique, uniquement sur demande explicite
    if official_answers_path() is None and synthetic_allowed():
        ensure_synthetic_data_on_disk(force=False)
        if logon_path.exists():
            users = pd.read_csv(logon_path, usecols=["user"])["user"].dropna().astype(str).unique()
            return sorted(users.tolist())

    return []


def known_insiders() -> pd.DataFrame:
    """Table de vérité terrain : utilisateur, scénario, période d'activité anormale."""
    return load_ground_truth()


@lru_cache(maxsize=1)
def load_psychometric() -> pd.DataFrame:
    """Charge les profils Big Five lorsqu'ils sont disponibles.

    Cette table enrichit le contexte utilisateur mais ne constitue pas une
    vérité terrain et ne doit pas être utilisée comme label d'attaque.
    """
    path = DATA_DIR / "psychometric.csv"
    if not path.exists():
        return pd.DataFrame(columns=PSYCHOMETRIC_COLUMNS)
    frame = pd.read_csv(path)
    missing = sorted(set(PSYCHOMETRIC_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(
            f"Colonnes psychométriques manquantes dans {path.name}: {', '.join(missing)}"
        )
    frame["user_id"] = frame["user_id"].astype(str)
    return frame


def user_raw_events(user: str, max_events: int = 5000) -> pd.DataFrame:
    """Reconstitue, pour un utilisateur donné, la séquence chronologique de ses
    événements bruts toutes sources confondues.

    Utilise un traitement par morceaux (chunks) pour les fichiers volumineux afin
    d'éviter toute saturation de la mémoire vive.
    """
    frames: list[pd.DataFrame] = []
    str_user = str(user).strip()

    for source in ["logon", "device", "http", "email", "file"]:
        path = DATA_DIR / f"{source}.csv"
        if not path.exists():
            continue

        file_size = path.stat().st_size
        # Fichiers légers (<10 Mo) : lecture directe
        if file_size < 10 * 1024 * 1024:
            try:
                df = pd.read_csv(path)
                if "user" in df.columns:
                    sub = df[df["user"].astype(str) == str_user].copy()
                    sub["source"] = source
                    frames.append(sub)
            except Exception:
                continue
        else:
            # Fichiers volumineux (ex: http.csv 14 Go) : lecture par morceaux
            try:
                user_chunks = []
                for chunk in pd.read_csv(path, chunksize=CHUNK_SIZE):
                    if "user" in chunk.columns:
                        sub = chunk[chunk["user"].astype(str) == str_user]
                        if not sub.empty:
                            user_chunks.append(sub.copy())
                if user_chunks:
                    merged_chunks = pd.concat(user_chunks, ignore_index=True)
                    merged_chunks["source"] = source
                    frames.append(merged_chunks)
            except Exception:
                continue

    if not frames:
        return pd.DataFrame()

    out = pd.concat(frames, ignore_index=True, sort=False)
    if "date" in out.columns:
        out["date"] = pd.to_datetime(out["date"], errors="coerce")
        out = out.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    return out.head(max_events)
