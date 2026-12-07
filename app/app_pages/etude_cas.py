"""Étude de cas par scénario : ce que l'approche reconnaît de chaque type d'initié.

Lit `results/etude_cas_scenarios_*.parquet`, produits par
`python -m experiments.run_etude_cas_scenarios` (outil de l'approche, test seul,
analyse descriptive).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import altair as alt
import pandas as pd
import streamlit as st

from app.components.cards import render_kpi_card
from app.components.formatting import download_table, fr, fr_table
from app.components.navigation import render_page_header
from app.theme import COLOR_ACCENT, COLOR_ERROR, COLOR_PRIMARY, COLOR_SUCCESS
from src.config import RESULTS_DIR

render_page_header(
    "Étude de cas par scénario",
    "Quels comportements l'approche reconnaît-elle pour chaque type d'initié ? Les indicateurs attendus, "
    "déduits de la description CERT, comparés à ceux qui portent réellement le score.",
    icon="models",
)

SCENARIOS = {
    1: ("Exfiltration nocturne",
        "Connexions la nuit, première utilisation d'une clé USB, publication sur un site de divulgation, puis départ.",
        "connexions hors heures, branchements et retraits USB, USB hors des horaires habituels, sites de divulgation"),
    2: ("Départ vers un concurrent",
        "Recherche d'emploi, contact d'un concurrent, copie de données sur clé USB avant le départ.",
        "sites d'emploi, courriels externes, branchements USB, copies de fichiers sur clé"),
    3: ("Sabotage par un administrateur",
        "Enregistreur de frappe sur le poste d'un supérieur, puis courriel alarmant envoyé en son nom à tout le personnel.",
        "fichier exécutable, connexions sur un autre poste, courriels et pièces jointes"),
}
FICHIERS = ("detection", "variables", "inities", "familles")
if not all((RESULTS_DIR / f"etude_cas_scenarios_{f}.parquet").exists() for f in FICHIERS):
    st.warning("Résultats absents. Lancez `python -m experiments.run_etude_cas_scenarios`.")
    st.stop()
det, var, ini, fam = (pd.read_parquet(RESULTS_DIR / f"etude_cas_scenarios_{f}.parquet") for f in FICHIERS)

st.caption(
    "Contributions de Shapley de l'outil de l'approche (XGBoost moyenné sur 5 graines, jeu `ueba_robust`), "
    "moyennées sur les journées malveillantes du test. Niveau « élevée » : 1 % de faux positifs fixé sur la "
    "validation. Analyse descriptive : rien n'est réglé. Source : `results/etude_cas_scenarios.md`."
)

cols = st.columns(len(det))
for col, row in zip(cols, det.itertuples()):
    with col:
        render_kpi_card(
            f"Scénario {row.scenario} — {SCENARIOS[row.scenario][0]}",
            f"{fr(row.rappel_niveau_eleve * 100, 0)} % alertées",
            [COLOR_PRIMARY, COLOR_ACCENT, COLOR_ERROR][(row.scenario - 1) % 3],
            help_text=f"{row.journees_malveillantes} journées malveillantes, {row.inities_alertes} / {row.inities} initiés alertés",
        )

st.markdown("---")
choix = st.segmented_control(
    "Scénario", options=list(det["scenario"]), default=int(det["scenario"].iloc[0]),
    format_func=lambda s: f"{s}. {SCENARIOS[s][0]}", key="etude_cas_scenario",
)
s = int(choix or det["scenario"].iloc[0])
titre, deroulement, attendus = SCENARIOS[s]
st.subheader(f"Scénario {s} : {titre.lower()}")
st.markdown(f"**Déroulement (CERT).** {deroulement}  \n**Indicateurs attendus.** {attendus}.")
if s == 3:
    st.warning("Un seul initié et deux journées au test : ce scénario est décrit, pas interprété.")

top = var[var["scenario"].eq(s)].copy()
top["Attendu"] = top["attendue"].map({True: "oui", False: "non"})
for col in ("valeur_malveillantes", "valeur_normales"):
    top[col] = top[col].round(2) + 0.0  # évite « -0,00 »
c1, c2 = st.columns([1.3, 1])
with c1:
    st.markdown("**Les six indicateurs qui portent le plus le score**")
    st.altair_chart(
        alt.Chart(top).mark_bar().encode(
            x=alt.X("contribution_moyenne:Q", title="Contribution de Shapley moyenne"),
            y=alt.Y("libelle:N", sort="-x", title=None, axis=alt.Axis(labelLimit=320, labelOverlap=False)),
            color=alt.Color("Attendu:N", scale=alt.Scale(domain=["oui", "non"], range=[COLOR_SUCCESS, COLOR_ERROR]),
                            legend=alt.Legend(orient="bottom", title="Indicateur attendu")),
            tooltip=["libelle", "famille", alt.Tooltip("contribution_moyenne:Q", format=".2f")],
        ).properties(height=300),
        width="stretch",
    )
with c2:
    st.markdown("**Part de chaque famille dans les contributions**")
    parts = fam[fam["scenario"].eq(s)]
    st.altair_chart(
        alt.Chart(parts).mark_arc(innerRadius=50).encode(
            theta="part_contributions:Q",
            color=alt.Color("famille:N", legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["famille", alt.Tooltip("part_contributions:Q", format=".0%")],
        ).properties(height=260),
        width="stretch",
    )

st.dataframe(
    fr_table(top[["libelle", "famille", "contribution_moyenne", "valeur_malveillantes", "valeur_normales", "Attendu"]]
             .rename(columns={"libelle": "Indicateur", "famille": "Famille", "contribution_moyenne": "Contribution",
                              "valeur_malveillantes": "Valeur (malveillantes)", "valeur_normales": "Valeur (normales)"}),
             decimals=2),
    hide_index=True, width="stretch",
)
download_table(top, f"etude_cas_scenario_{s}")

st.markdown("**Initié représentatif** (le plus de journées malveillantes au test)")
r = ini[ini["scenario"].eq(s)].iloc[0]
st.markdown(
    f"**{r['initie']}** : {r['malveillantes_alertees']} journées malveillantes alertées sur {r['journees_malveillantes']} ; "
    f"première journée malveillante le {pd.Timestamp(r['premiere_malveillante']):%d/%m/%Y}, "
    + ("première alerte le même jour" if r["jours_alerte_avant"] == 0 else
       f"première alerte le {pd.Timestamp(r['premiere_alerte']):%d/%m/%Y}")
    + f" ; {r['fausses_alertes_avant']} fausse alerte avant l'attaque.  \n"
    f"Journée la mieux notée ({pd.Timestamp(r['journee_la_mieux_notee']):%d/%m/%Y}, score {fr(r['score'], 4)}) : "
    f"{r['variables'].replace('.', ',')}."
)
st.info(
    "**Lecture d'ensemble.** L'usage inhabituel des clés USB, mesuré par rapport aux habitudes de chacun, est le "
    "signal commun aux trois scénarios. Le scénario 1 est reconnu par ses six indicateurs attendus ; le scénario 2 "
    "surtout comme un écart aux habitudes (profil personnel). Les contributions disent ce qui pèse dans le score, "
    "pas la cause de l'incident.",
    icon=":material/lightbulb:",
)

# --- Pas à pas d'une alerte (figure 4.4 du mémoire) ---------------------------
PAS = RESULTS_DIR / "pas_a_pas.json"
if PAS.exists():
    import json

    p = json.loads(PAS.read_text(encoding="utf-8"))
    st.markdown("---")
    st.subheader(f"Pas à pas : une journée de {p['user']}, du journal brut à la file d'enquêtes")
    st.caption(
        f"Initié du scénario {p['scenario']}, première journée malveillante le "
        f"{pd.Timestamp(p['premiere_malveillante']):%d/%m/%Y}. Source : `results/pas_a_pas.json` "
        "(`python -m experiments.export_pas_a_pas`)."
    )
    heures = lambda h: ", ".join(x.replace(":", " h ") for x in h)  # noqa: E731
    ind = p["indicateurs"]
    etapes = [
        (":material/description:", f"1. Journaux bruts du {pd.Timestamp(p['date']):%d/%m/%Y}",
         f"Connexion à {heures(p['logon'])}, déconnexion à {heures(p['logoff'])} ; "
         f"{len(p['usb_branchements'])} branchements de clé USB ({heures(p['usb_branchements'])}) et "
         f"{len(p['usb_retraits'])} retraits ; visites de sites d'emploi."),
        (":material/tune:", "2. Indicateurs (63 variables, sans information future)",
         (lambda t: t[:1].upper() + t[1:])(" ; ".join(f"{i['libelle']} : {fr(i['valeur'], 1)}" for i in ind)) + "."),
        (":material/speed:", "3. Score journalier",
         f"Moyenne de cinq XGBoost, rang centile **{fr(p['score'], 4)}** ≥ seuil « élevée » {fr(p['seuil_eleve'], 3)} : "
         f"alerte, l'une des {p['alertes_du_jour']} levées pour {p['employes_actifs']} employés actifs."),
        (":material/group:", "4. Niveau employé",
         f"Risque = maximum des cinq dernières journées actives, {fr(p['risque'], 4)} : "
         f"**{p['rang_employe']}e** des employés à examiner ce jour-là (file de cinq), présent dans la file depuis le "
         f"{pd.Timestamp(p['entree_file']):%d/%m/%Y}."),
        (":material/psychology:", "5. Explication",
         "Contributions au score : " + " ; ".join(f"{i['libelle']} ({fr(i['contribution'], 2)})" for i in ind)
         + ". *Vérité CERT, inconnue de l'analyste : journée "
         + ("malveillante" if p["label"] else "normale") + ".*"),
    ]
    for _, titre, texte in etapes:
        with st.container(border=True):
            st.markdown(f"**{titre}**  \n{texte}")
