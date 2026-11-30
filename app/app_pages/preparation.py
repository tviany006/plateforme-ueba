"""Contrôle d'intégrité : sources CERT, labels, table jour-utilisateur et découpage."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import streamlit as st

from app.components.cards import render_info_box, render_kpi_card
from app.components.formatting import download_table, fr, fr_table
from app.components.navigation import render_page_header
from app.theme import COLOR_ERROR, COLOR_PRIMARY, COLOR_SUCCESS, COLOR_WARNING
from src.config import HOLDOUT_BUFFER_DAYS, RESULTS_DIR

render_page_header(
    "Contrôle d'intégrité des données",
    "Les journaux CERT sont-ils complets et le découpage chronologique est-il étanche ?",
    icon="quality",
)

SOURCES_PATH = RESULTS_DIR / "data_integrity_sources.parquet"
REPORT_PATH = RESULTS_DIR / "data_integrity.json"
SPLIT_PATH = RESULTS_DIR / "split_summary.parquet"


@st.cache_data(show_spinner=False)
def _load(mtime: float):
    sources = pd.read_parquet(SOURCES_PATH) if SOURCES_PATH.exists() else pd.DataFrame()
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8")) if REPORT_PATH.exists() else {}
    split = pd.read_parquet(SPLIT_PATH) if SPLIT_PATH.exists() else pd.DataFrame()
    return sources, report, split


sources, report, split = _load(max((p.stat().st_mtime for p in (SOURCES_PATH, REPORT_PATH, SPLIT_PATH) if p.exists()), default=0))
if sources.empty or not report:
    st.warning("Rapport absent. Lancez `python -m experiments.run_data_integrity` (lecture complète des journaux, environ 10 min).")
    st.stop()

daily = report["daily_table"]
labels = report["labels"]
k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card("Événements lus", fr(sources["lignes"].sum(), 0), COLOR_PRIMARY,
                    help_text=f"{len(sources)} journaux, {fr(sources['taille_mo'].sum() * 2**20 / 1e9, 1)} Go")
with k2:
    render_kpi_card("Journées-utilisateur", fr(daily["lignes"], 0), COLOR_SUCCESS,
                    help_text=f"{daily['utilisateurs']} utilisateurs, {daily['jours']} jours")
with k3:
    render_kpi_card("Journées malveillantes", fr(daily["journees_positives"], 0), COLOR_WARNING,
                    help_text=f"{daily['inities_labellises']} initiés, d'après les observables CERT")
with k4:
    problems = int(daily["doublons_user_date"] + daily["valeurs_manquantes"] + sources["dates_illisibles"].sum())
    render_kpi_card("Anomalies détectées", str(problems), COLOR_SUCCESS if problems == 0 else COLOR_ERROR,
                    help_text="Doublons, valeurs manquantes et dates illisibles")

st.subheader("Sources CERT r4.2")
st.dataframe(
    fr_table(sources, decimals=1, integers=("lignes", "utilisateurs", "dates_illisibles")),
    hide_index=True, width="stretch",
)
download_table(sources, "integrite_sources")

st.subheader("Étiquettes et table journée-utilisateur")
checks = pd.DataFrame([
    {"Contrôle": "Initiés listés dans insiders.csv", "Résultat": str(labels["insiders"]),
     "Statut": "OK" if labels["insiders"] == 70 else "À vérifier"},
    {"Contrôle": "Initiés couverts par des observables", "Résultat": str(labels["observables_users"]),
     "Statut": "OK" if not labels["users_sans_observable"] else "À vérifier"},
    {"Contrôle": "Journées malveillantes (observables)", "Résultat": fr(labels["jours_malveillants"], 0), "Statut": "Information"},
    {"Contrôle": "Journées malveillantes par scénario",
     "Résultat": ", ".join(f"scénario {k} : {v}" for k, v in labels["jours_par_scenario"].items()), "Statut": "Information"},
    {"Contrôle": "Doublons (utilisateur, date)", "Résultat": str(daily["doublons_user_date"]),
     "Statut": "OK" if daily["doublons_user_date"] == 0 else "À corriger"},
    {"Contrôle": "Valeurs manquantes", "Résultat": str(daily["valeurs_manquantes"]),
     "Statut": "OK" if daily["valeurs_manquantes"] == 0 else "À corriger"},
    {"Contrôle": "Période couverte", "Résultat": f"{daily['date_min']} → {daily['date_max']}", "Statut": "Information"},
])
st.dataframe(checks, hide_index=True, width="stretch")

st.subheader("Découpage chronologique 55/15/30")
render_info_box(
    title="Étanchéité temporelle",
    text=(
        f"Les {HOLDOUT_BUFFER_DAYS} premiers jours de la validation et du test sont retirés (zone tampon), et chaque "
        "incident appartient à la seule partition où il commence. Ces règles sont vérifiées par "
        "<code>tests/test_leakage.py</code>. Le test ne sert qu'au calcul final ; seuils et hyperparamètres sont "
        "choisis sur la validation."
    ),
    type_="info",
)
if split.empty:
    st.info("Lancez `python -m experiments.run_full_model_comparison` pour produire `results/split_summary.parquet`.")
else:
    view = split.copy()
    for column in ("start", "end"):
        view[column] = pd.to_datetime(view[column]).dt.strftime("%d/%m/%Y")
    st.dataframe(fr_table(view), hide_index=True, width="stretch")
    gaps = []
    ordered = split.sort_values("start").reset_index(drop=True)
    for previous, current in zip(ordered.itertuples(), ordered.iloc[1:].itertuples()):
        gap = (pd.Timestamp(current.start) - pd.Timestamp(previous.end)).days
        gaps.append({"Frontière": f"{previous.partition} → {current.partition}", "Écart (jours)": gap,
                     "Statut": "OK" if gap >= HOLDOUT_BUFFER_DAYS else "À corriger"})
    st.dataframe(pd.DataFrame(gaps), hide_index=True, width="stretch")
    st.caption("Écart = jours entre la fin d'une partition et le début de la suivante ; il doit couvrir la zone tampon.")

st.caption("Sources : `results/data_integrity_sources.parquet`, `results/data_integrity.json`, `results/split_summary.parquet`.")
