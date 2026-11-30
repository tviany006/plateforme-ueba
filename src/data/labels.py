"""
Étiquetage des journées-utilisateurs du jeu CERT r4.2.

Le label d'une journée-utilisateur suit la définition de l'introduction v6, §2 :

    « Elle est étiquetée malveillante si elle contient au moins une action
      relevant d'un scénario d'attaque. »

Cette définition se lit dans les fichiers d'observables officiels
(`answers/r4.2-*/r4.2-*-USERID.csv`), qui énumèrent les actions malveillantes
réelles, et NON dans les intervalles `[start, end]` de `answers/insiders.csv` :
un intervalle couvre toute la période d'un scénario, y compris les journées où
l'utilisateur n'a commis aucune action malveillante. Compter les intervalles
conduit à une sur-évaluation de 41 % du nombre de positifs (1364 au lieu de 966
sur le r4.2), ce qui déforme la prévalence et donc toutes les métriques.

Seules les journées où **l'initié lui-même** a produit une action sont
étiquetées. Les événements de la victime dont l'identité est usurpée (scénario 3,
où l'administrateur se connecte sous le compte de son supérieur) sont présents
dans le même fichier d'observables mais ne rendent pas la victime malveillante :
le total incluant ces événements serait de 986 au lieu de 966.
"""
from __future__ import annotations

import csv
import glob
from functools import lru_cache
from pathlib import Path

import pandas as pd

from src.config import CERT_RELEASE, DATA_DIR, SYNTHETIC_SCENARIOS
from src.data.loader import load_ground_truth

ANSWERS_DIR = DATA_DIR / "answers"

# Les fichiers d'observables ne sont pas des CSV réguliers : les lignes sont de
# longueur variable et la première colonne indique le type d'événement. Les
# colonnes utiles sont donc repérées par position (cf. answers/readme.txt).
_DATE_COLUMN = 2
_USER_COLUMN = 3
_MIN_COLUMNS = 4
_OBSERVABLE_DATE_FORMAT = "%m/%d/%Y %H:%M:%S"

LABEL_COLUMNS: tuple[str, ...] = ("user", "date", "label", "scenario")


def observable_files() -> list[Path]:
    """Fichiers d'observables de la release étudiée, triés."""
    pattern = str(ANSWERS_DIR / f"r{CERT_RELEASE}-*" / "*.csv")
    return sorted(Path(path) for path in glob.glob(pattern))


def _scenario_of_file(path: Path) -> int:
    """`r4.2-2-TNM0961.csv` -> 2."""
    parts = path.stem.split("-")
    return int(parts[1])


def _user_of_file(path: Path) -> str:
    """`r4.2-2-TNM0961.csv` -> `TNM0961`."""
    return "-".join(path.stem.split("-")[2:])


@lru_cache(maxsize=1)
def load_observable_days() -> pd.DataFrame:
    """Journées malveillantes déduites des observables, une ligne par couple
    (utilisateur, jour) avec le numéro de scénario correspondant.

    Le cache est explicite : l'analyse des 70 fichiers n'est faite qu'une fois
    par processus, les appels suivants étant servis depuis la mémoire.
    """
    files = observable_files()
    if not files:
        return pd.DataFrame(columns=["user", "date", "scenario"])

    rows: set[tuple[str, pd.Timestamp, int]] = set()
    for path in files:
        insider = _user_of_file(path)
        scenario = _scenario_of_file(path)
        with path.open(newline="", encoding="utf-8", errors="replace") as handle:
            for record in csv.reader(handle):
                if len(record) < _MIN_COLUMNS:
                    continue
                if record[_USER_COLUMN].strip() != insider:
                    continue
                stamp = pd.to_datetime(
                    record[_DATE_COLUMN], errors="coerce", format=_OBSERVABLE_DATE_FORMAT
                )
                if pd.isna(stamp):
                    continue
                rows.add((insider, stamp.floor("D"), scenario))

    if not rows:
        return pd.DataFrame(columns=["user", "date", "scenario"])

    frame = pd.DataFrame(sorted(rows), columns=["user", "date", "scenario"])
    frame["date"] = pd.to_datetime(frame["date"])
    return frame


def observables_available() -> bool:
    """Indique si les observables officiels sont exploitables."""
    return not load_observable_days().empty


def _interval_labels(feats: pd.DataFrame) -> pd.DataFrame:
    """Étiquetage de secours par intervalles `[start, end]`.

    Utilisé uniquement lorsque les observables officiels sont absents : c'est
    le cas du jeu synthétique de développement, dont `answers.csv` fournit des
    décalages `start_day` / `length_days` plutôt que des dates.
    """
    out = pd.DataFrame(
        {"user": feats["user"].astype(str), "date": pd.to_datetime(feats["date"]).dt.floor("D")}
    )
    out["label"] = 0
    out["scenario"] = 0

    truth = load_ground_truth()
    if truth.empty:
        return out

    if {"start", "end"}.issubset(truth.columns):
        for _, row in truth.iterrows():
            start = pd.Timestamp(row["start"]).floor("D")
            end = pd.Timestamp(row["end"]).floor("D")
            mask = out["user"].eq(str(row["user"])) & out["date"].between(start, end)
            out.loc[mask, "label"] = 1
            out.loc[mask, "scenario"] = int(row["scenario"])
        return out

    day_zero = out["date"].min()
    offsets = (out["date"] - day_zero).dt.days
    scenario_numbers = {name: index + 1 for index, name in enumerate(SYNTHETIC_SCENARIOS)}
    for _, row in truth.iterrows():
        mask = (
            out["user"].eq(str(row["user"]))
            & offsets.ge(row["start_day"])
            & offsets.lt(row["start_day"] + row["length_days"])
        )
        out.loc[mask, "label"] = 1
        # Le jeu synthétique nomme ses scénarios par chaîne : on les ramène à un
        # numéro stable, dans l'ordre déclaré par la configuration.
        out.loc[mask, "scenario"] = scenario_numbers.get(str(row["scenario"]), 0)
    return out


def build_label_table(feats: pd.DataFrame | None = None) -> pd.DataFrame:
    """Table `user, date, label, scenario` alignée sur les journées observées.

    L'appelant fournit la table de caractéristiques (au minimum les colonnes
    `user` et `date`) ; seules les journées réellement présentes sont étiquetées.
    """
    if feats is None:
        from src.data.features import build_daily_features

        feats = build_daily_features()

    observed = pd.DataFrame(
        {
            "user": feats["user"].astype(str),
            "date": pd.to_datetime(feats["date"]).dt.floor("D"),
        }
    )

    if not observables_available():
        return _interval_labels(feats)

    observables = load_observable_days()
    merged = observed.merge(
        observables.assign(label=1), on=["user", "date"], how="left"
    )
    merged["label"] = merged["label"].fillna(0).astype(int)
    merged["scenario"] = merged["scenario"].fillna(0).astype(int)
    return merged[list(LABEL_COLUMNS)]


def attach_labels(feats: pd.DataFrame) -> pd.DataFrame:
    """Ajoute les colonnes `label` et `scenario` à une table de caractéristiques."""
    labels = build_label_table(feats)
    frame = feats.drop(columns=[c for c in ("label", "scenario") if c in feats.columns]).copy()
    frame["user"] = frame["user"].astype(str)
    frame["date"] = pd.to_datetime(frame["date"]).dt.floor("D")
    frame = frame.merge(labels, on=["user", "date"], how="left")
    frame["label"] = frame["label"].fillna(0).astype(int)
    frame["scenario"] = frame["scenario"].fillna(0).astype(int)
    return frame


def dataset_integrity_report() -> dict[str, object]:
    """Contrôles croisés entre `insiders.csv` et les fichiers d'observables.

    Ces vérifications alimentent la page « Contrôle intégrité » de l'application
    et le tableau des caractéristiques du jeu de données du mémoire.
    """
    truth = load_ground_truth()
    observables = load_observable_days()

    insiders = set(truth["user"].astype(str)) if not truth.empty else set()
    covered = set(observables["user"].astype(str)) if not observables.empty else set()

    per_scenario = (
        observables.groupby("scenario")["user"].nunique().to_dict()
        if not observables.empty
        else {}
    )
    days_per_scenario = (
        observables.groupby("scenario").size().to_dict() if not observables.empty else {}
    )

    return {
        "insiders": len(insiders),
        "observables_users": len(covered),
        "users_sans_observable": sorted(insiders - covered),
        "users_hors_insiders": sorted(covered - insiders),
        "jours_malveillants": int(len(observables)),
        "utilisateurs_par_scenario": per_scenario,
        "jours_par_scenario": days_per_scenario,
    }
