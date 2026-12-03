"""Point d'entrée de la plateforme UEBA : configuration commune et navigation.

Lancement : `streamlit run app/streamlit_app.py`. Les pages sont dans
`app/app_pages/` ; elles ne font que lire les résultats figés de `results/`.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

PAGES_DIR = Path(__file__).resolve().parent / "app_pages"


def page(file: str, title: str, icon: str, default: bool = False) -> st.Page:
    return st.Page(PAGES_DIR / file, title=title, icon=icon, url_path=Path(file).stem, default=default)


PAGES = {
    "": [
        page("accueil.py", "Accueil", ":material/home:", default=True),
        page("approche.py", "L'approche proposée", ":material/account_tree:"),
    ],
    "Données": [
        page("donnees.py", "Données CERT r4.2", ":material/database:"),
        page("features.py", "Variables", ":material/tune:"),
        page("preparation.py", "Contrôle d'intégrité", ":material/fact_check:"),
    ],
    "Résultats": [
        page("hypotheses.py", "Hypothèses", ":material/rule:"),
        page("synthese.py", "Synthèse visuelle", ":material/dashboard:"),
        page("modeles.py", "Sélection du modèle", ":material/leaderboard:"),
        page("volume_web.py", "Artefact du volume web", ":material/warning:"),
        page("reglage.py", "Réglage et ablation", ":material/science:"),
        page("walk_forward.py", "Robustesse temporelle", ":material/timeline:"),
        page("risque_employe.py", "Risque par employé", ":material/person_alert:"),
        page("etude_cas.py", "Étude de cas par scénario", ":material/manage_search:"),
    ],
    "Démonstration": [
        page("scoring_live.py", "Scoring au fil de l'eau", ":material/play_circle:"),
        page("explicabilite.py", "Explicabilité", ":material/insights:"),
        page("audit.py", "Console d'audit SOC", ":material/shield:"),
    ],
}

st.set_page_config(page_title="Analyse comportementale — Menaces internes", page_icon=":material/shield:", layout="wide")
st.navigation(PAGES, position="top").run()
