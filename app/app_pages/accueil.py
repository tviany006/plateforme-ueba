"""Accueil : l'approche proposée, ses chiffres clés, les scénarios CERT et l'accès aux pages."""
from __future__ import annotations

import sys
from textwrap import dedent
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st

from app.theme import (
    COLOR_ACCENT,
    COLOR_BG_DARK,
    COLOR_BG_SECONDARY,
    COLOR_BORDER,
    COLOR_ERROR,
    COLOR_PRIMARY,
    COLOR_SUCCESS,
    COLOR_TEXT_PRIMARY,
    COLOR_TEXT_SECONDARY,
    COLOR_WARNING,
    BORDER_RADIUS_LG,
    SHADOW_MD,
    SPACING_LG,
)
from app.components.navigation import render_page_header
from app.components.cards import render_kpi_card
from app.components.formatting import fr, pluriel
from app.components.plots import sankey_data_flow
from app.components.final_results import (
    CANDIDATES,
    FEATURE_SET_LABELS,
    MAIN_FEATURE_SET,
    analyst_loop,
    employee_level,
    final_model_composition,
    final_model_headline,
    final_scenarios,
    seed_stability,
)

st.html(
    dedent(
        f"""
    <style>
    [data-testid="stAppViewContainer"] {{ background: {COLOR_BG_DARK}; }}
    [data-testid="stMainBlockContainer"] {{ max-width: 1440px; padding-top: 1.5rem; padding-bottom: 3rem; }}
    .nav-card {{
        background: {COLOR_BG_SECONDARY};
        border: 1px solid {COLOR_BORDER};
        border-radius: {BORDER_RADIUS_LG};
        padding: {SPACING_LG};
        height: 100%;
        box-shadow: {SHADOW_MD};
    }}
    .scenario-pill {{
        display: inline-block; font-size: 11px; font-weight: 600;
        padding: 2px 8px; border-radius: 4px; margin-right: 6px;
    }}
    </style>
    """
    )
)

st.caption(
    "Plateforme d'analyse des résultats du mémoire · CERT r4.2 (données synthétiques) · "
    "résultats figés lus dans `results/`, sans calcul en direct"
)
render_page_header(
    "Proposition d'une analyse comportementale pour la détection des menaces internes",
    "Des indicateurs comportementaux (écart au profil personnel, aux horaires, aux pairs et au contenu), un modèle "
    "choisi sur la validation parmi quatre candidats, un risque par employé et une boucle de retour de l'analyste, "
    "évalués sur CERT r4.2 avec un protocole chronologique sans fuite.",
    icon="dashboard",
)

headline = final_model_headline()
with st.container(border=True):
    st.caption(
        f"Approche proposée sur le jeu principal `{MAIN_FEATURE_SET}` (variables UEBA sans volume web) — "
        "seuils fixés sur la validation, métriques calculées sur le test"
    )
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    if headline:
        with kpi1:
            render_kpi_card(
                "Prévalence du test", fr(headline["prevalence"], 2, percent=True), COLOR_WARNING,
                help_text=f"{headline['n_positive']} journées malveillantes sur {fr(headline['n_rows'], 0)} journées-utilisateur",
            )
        with kpi2:
            render_kpi_card(
                "AUC-PR de l'approche", fr(headline["auc_pr_final"]), COLOR_SUCCESS,
                help_text=(
                    f"{final_model_composition()}, choisi sur la validation parmi quatre candidats · "
                    f"hasard {fr(headline['prevalence'], 4)} (scores moyennés sur 5 graines)"
                ),
            )
        with kpi3:
            render_kpi_card(
                "Initiés détectés", f"{headline['insiders_detected']} / {headline['insiders_total']}", COLOR_PRIMARY,
                help_text=f"Délai médian : {pluriel(int(round(headline['median_delay'])), 'jour')} après le premier acte réel de l'initié",
            )
        with kpi4:
            render_kpi_card(
                "Alertes par jour", fr(headline["alerts_per_day"], 1), COLOR_ACCENT,
                help_text=f"Au seuil de 1 % de faux positifs · précision {fr(headline['precision'], 0, percent=True)}",
            )
    else:
        st.info(
            "Résultats finaux absents. Lancez `python -m experiments.run_tuned_paired_ensemble` "
            "puis `python -m experiments.run_final_model_eval`."
        )

    # Second niveau (risque par employé) et boucle de retour de l'analyste.
    employee = employee_level()
    loop = analyst_loop()
    if not employee.empty and not loop["scenarios"].empty:
        st.caption("Second niveau et boucle de l'analyste — test, file de 5 par jour")
        level = employee[employee["partition"].eq("test") & employee["budget"].eq(5)].set_index("niveau")
        loop_auc = loop["scenarios"].set_index("scenario")["auc_pr"]
        frozen, updated = float(loop_auc.iloc[0]), float(loop_auc.iloc[1])
        cold = loop["cold"]
        cold_test = cold[cold["partition"].eq("test")].iloc[0] if not cold.empty else None
        e1, e2, e3, e4 = st.columns(4)
        with e1:
            render_kpi_card(
                "Nouvelles enquêtes par jour",
                f"{fr(level.loc['journée', 'enquetes_par_jour'], 2)} → {fr(level.loc['employé', 'enquetes_par_jour'], 2)}",
                COLOR_PRIMARY, help_text="Niveau journée → niveau employé (maximum sur 5 jours actifs)",
            )
        with e2:
            render_kpi_card(
                "Employés à examiner",
                f"{int(level.loc['journée', 'employes_distincts'])} → {int(level.loc['employé', 'employes_distincts'])}",
                COLOR_ACCENT,
                help_text=f"Initiés détectés : {int(level.loc['employé', 'inities_detectes'])} / {int(level.loc['employé', 'inities'])}",
            )
        with e3:
            render_kpi_card(
                "Retour de l'analyste", f"{fr(frozen)} → {fr(updated)}", COLOR_SUCCESS,
                help_text="AUC-PR, modèle figé → réentraîné chaque semaine",
            )
        with e4:
            if cold_test is not None:
                render_kpi_card(
                    "Sans incident connu", f"{int(cold_test['inities_detectes'])} / {int(cold_test['inities'])}",
                    COLOR_ERROR, help_text="Initiés détectés : pas mieux qu'Isolation Forest seule",
                )

st.markdown("---")
st.subheader("Chaîne de traitement et sélection du modèle")
col_chart1, col_chart2 = st.columns([1.2, 1])
with col_chart1:
    st.markdown("**Des journaux bruts à la file d'alertes**")
    st.plotly_chart(sankey_data_flow(), width="stretch", config={"displayModeBar": False})
    st.caption(
        "Traitement par blocs : journaux CERT → 12 variables de base et variables UEBA (profil personnel, "
        "pairs, contenu) → score → triage."
    )
with col_chart2:
    stability = seed_stability(MAIN_FEATURE_SET)
    if not stability.empty:
        st.markdown("**Sélection du modèle : AUC-PR des quatre candidats (moyenne sur 10 graines)**")
        candidates = stability[stability["model"].isin(CANDIDATES)].assign(model=lambda f: f["model"].map(CANDIDATES))
        st.bar_chart(candidates, x="model", y="auc_pr_mean", sort="-auc_pr_mean", horizontal=True,
                     x_label="", y_label="AUC-PR moyenne")
        st.caption(f"Jeu {FEATURE_SET_LABELS[MAIN_FEATURE_SET]}, configurations Optuna. Les sept autres modèles "
                   "évalués figurent sur la page « Sélection du modèle ».")
    else:
        st.info("Lancez `python -m experiments.run_seed_stability --feature-set ueba_robust`.")

st.markdown("---")
st.subheader("Les trois scénarios de menace de CERT r4.2")
st.caption(
    "Descriptions d'après la documentation du jeu CERT r4.2. Résultats du modèle final sur le test "
    "(AUC-PR des journées du scénario contre toutes les journées normales)."
)
SCENARIOS = {
    1: ("SCÉNARIO 1 · FUITE", COLOR_ERROR, "Fuite vers l'extérieur",
        "Un employé qui ne travaillait pas après les heures commence à se connecter le soir, "
        "utilise une clé USB et transfère des données vers un site externe, puis quitte l'entreprise."),
    2: ("SCÉNARIO 2 · DÉPART", COLOR_WARNING, "Vol avant départ",
        "Un employé consulte des sites de recherche d'emploi, puis copie sur clé USB, bien plus "
        "que d'habitude, des données à emporter chez un concurrent."),
    3: ("SCÉNARIO 3 · SABOTAGE", COLOR_PRIMARY, "Administrateur mécontent",
        "Un administrateur installe un enregistreur de frappe sur le poste de son responsable, "
        "usurpe son identité pour envoyer un courriel alarmant, puis quitte l'entreprise."),
}
scenario_results = final_scenarios()
if not scenario_results.empty:
    scenario_results = scenario_results[scenario_results["score"].eq("modèle final")].set_index("scenario")
for column, (scenario, (pill, color, title, text)) in zip(st.columns(3), SCENARIOS.items()):
    if scenario in scenario_results.index:
        row = scenario_results.loc[scenario]
        interpretable = row["journees_positives"] >= 10 and row["inities"] > 1
        result = (
            f"AUC-PR {fr(row['auc_pr'])} · {int(row['journees_positives'])} journées, {int(row['inities'])} initiés"
            if interpretable
            else f"Non interprétable : {int(row['journees_positives'])} journées, {int(row['inities'])} initié au test"
        )
        result_color = COLOR_SUCCESS if interpretable else COLOR_TEXT_SECONDARY
    else:
        result, result_color = "Résultat absent", COLOR_TEXT_SECONDARY
    with column:
        st.html(
            dedent(
                f"""
            <div class="nav-card">
                <span class="scenario-pill" style="background: rgba(45, 108, 223, 0.12); color: {color};">{pill}</span>
                <h4 style="margin: 8px 0 4px 0; color: {COLOR_TEXT_PRIMARY};">{title}</h4>
                <p style="font-size: 13px; color: {COLOR_TEXT_SECONDARY}; line-height: 1.4;">{text}</p>
                <div style="margin-top: 12px; font-size: 12px; color: {result_color}; font-weight: 600;">{result}</div>
            </div>
            """
            )
        )

st.markdown("---")
st.subheader("Parcourir la plateforme")
SECTIONS = {
    "L'approche": [
        ("app_pages/approche.py", "L'approche proposée", "Architecture de bout en bout et une journée vue par l'analyste."),
    ],
    "Données": [
        ("app_pages/donnees.py", "Données CERT r4.2", "Volumétrie, déséquilibre des classes et activité dans le temps."),
        ("app_pages/features.py", "Variables", "12 variables de base et familles de variables UEBA."),
        ("app_pages/preparation.py", "Contrôle d'intégrité", "Schémas des sources et effectifs du découpage 55/15/30."),
    ],
    "Résultats": [
        ("app_pages/hypotheses.py", "Hypothèses", "Verdict chiffré de HP, HS1, HS2 (employé) et HS3 (boucle)."),
        ("app_pages/synthese.py", "Synthèse visuelle", "Diagrammes et graphiques de présentation, exportables en PNG."),
        ("app_pages/modeles.py", "Sélection du modèle", "Quatre candidats, trois jeux, tests appariés, modèle retenu."),
        ("app_pages/volume_web.py", "Artefact du volume web", "Pourquoi le volume web gonfle les scores sur CERT."),
        ("app_pages/reglage.py", "Réglage et ablation", "Optuna, ablation UEBA et courbes d'apprentissage."),
        ("app_pages/walk_forward.py", "Robustesse temporelle", "Validation glissante sur 5 plis : XGBoost, LSTM, GRU et combinaison."),
        ("app_pages/risque_employe.py", "Risque par employé", "Second niveau : charge de l'analyste, file du jour, risque d'un employé."),
        ("app_pages/boucle_analyste.py", "Retour de l'analyste", "Modèle figé contre mis à jour, démarrage sans incident connu."),
    ],
    "Démonstration": [
        ("app_pages/scoring_live.py", "Scoring au fil de l'eau", "Rejeu des scores d'un employé, curseur de faux positifs."),
        ("app_pages/explicabilite.py", "Explicabilité", "Contributions SHAP du meilleur modèle de chaque famille."),
        ("app_pages/audit.py", "Console d'audit SOC", "File d'alertes du modèle final au taux choisi."),
    ],
}
for section, entries in SECTIONS.items():
    st.markdown(f"**{section}**")
    with st.container(horizontal=True):
        for path, title, description in entries:
            with st.container(border=True, width=320):
                st.page_link(path, label=title)
                st.caption(description)

st.markdown("---")
st.caption(
    "Mémoire de master — Proposition d'une analyse comportementale pour la détection des menaces internes (CERT r4.2). Tous les chiffres proviennent des fichiers de `results/` ; "
    "les données CERT sont synthétiques et ne décrivent aucune personne réelle."
)
