"""Démonstration : rejeu jour par jour des scores du modèle final pour un utilisateur."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import altair as alt
import pandas as pd
import streamlit as st

from app.components.cards import render_info_box, render_kpi_card
from app.components.final_results import MAIN_FEATURE_SET, final_model_composition, final_scores
from app.components.formatting import fr, fr_table
from app.components.navigation import render_page_header
from app.theme import COLOR_ERROR, COLOR_PRIMARY, COLOR_SUCCESS, COLOR_WARNING

render_page_header(
    "Scoring au fil de l'eau — rejeu du test",
    "Rejoue, jour après jour, les scores du modèle final pour un utilisateur, au taux de faux positifs choisi.",
    icon="live",
)

scores = final_scores()
if scores.empty:
    st.warning("Scores absents. Lancez `python -m experiments.run_final_model_eval --feature-set ueba_robust`.")
    st.stop()

FPR_OPTIONS = {0.005: "0,5 %", 0.01: "1 %", 0.02: "2 %", 0.05: "5 %"}
insiders = sorted(scores.loc[scores["label"].eq(1), "user"].unique())
others = sorted(set(scores["user"]) - set(insiders))

render_info_box(
    title="Ce que montre cette page",
    text=(
        "Les scores sont ceux calculés une fois pour toutes sur le test par "
        f"<code>experiments/run_final_model_eval.py</code> (modèle final : {final_model_composition()}, "
        "choisi sur la validation, jeu "
        f"<code>{MAIN_FEATURE_SET}</code>). Le seuil correspond au taux de faux positifs choisi, "
        "mesuré sur la <strong>validation</strong> : on simule le réglage qu'aurait fait un SOC avant la "
        "mise en service. Aucun modèle n'est réentraîné ici."
    ),
    type_="info",
)

with st.container(border=True):
    c1, c2, c3 = st.columns([1.2, 1, 1.4])
    population = c1.segmented_control(
        "Utilisateurs", options=["Initiés du test", "Autres utilisateurs"],
        default="Initiés du test", required=True, key="live_population",
    )
    user = c2.selectbox(
        "Utilisateur", insiders if population == "Initiés du test" else others, key="live_user"
    )
    fpr = c3.segmented_control(
        "Taux de faux positifs visé", options=list(FPR_OPTIONS), format_func=FPR_OPTIONS.get,
        default=0.01, required=True, key="live_fpr",
        help="Le seuil est le quantile des scores des journées normales de la validation.",
    )

threshold = float(scores[f"threshold_fpr_{fpr:g}"].iloc[0])
user_days = scores[scores["user"].eq(user)].sort_values("date").reset_index(drop=True)
day_index = st.slider(
    "Jour rejoué", 1, len(user_days), len(user_days), key="live_day",
    help="Faites glisser pour rejouer le flux jusqu'à ce jour.",
)
replayed = user_days.iloc[:day_index].assign(
    alerte=lambda f: f["final"] >= threshold,
    statut=lambda f: f["label"].map({1: "Journée malveillante", 0: "Journée normale"}),
)
today = replayed.iloc[-1]

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card("Date rejouée", pd.Timestamp(today["date"]).strftime("%d/%m/%Y"), COLOR_PRIMARY)
with k2:
    render_kpi_card("Score du jour", f"{fr(today['final'], 3)}",
                    COLOR_ERROR if today["final"] >= threshold else COLOR_SUCCESS,
                    help_text=f"Seuil {fr(threshold, 3)} (TFP {FPR_OPTIONS[fpr]} en validation)")
with k3:
    render_kpi_card("Alertes jusqu'ici", str(int(replayed["alerte"].sum())), COLOR_WARNING)
with k4:
    first_bad = replayed.loc[replayed["label"].eq(1), "date"].min()
    first_hit = replayed.loc[replayed["alerte"] & replayed["label"].eq(1), "date"].min()
    if pd.isna(first_bad):
        value, note = "—", "Aucune journée malveillante rejouée"
    elif pd.isna(first_hit):
        value, note = "Non détecté", "Pas encore d'alerte sur une journée malveillante"
    else:
        value, note = f"{(first_hit - first_bad).days} j", "Entre la première action malveillante et la première alerte"
    render_kpi_card("Délai de détection", value, COLOR_PRIMARY, help_text=note)

base = alt.Chart(replayed).encode(x=alt.X("date:T", title=None, axis=alt.Axis(format="%d/%m")))
line = base.mark_line(color="#8B95A7").encode(y=alt.Y("final:Q", title="Score (rang centile)", scale=alt.Scale(domain=[0, 1])))
points = base.mark_circle(size=70).encode(
    y="final:Q",
    color=alt.Color("statut:N", title=None,
                    scale=alt.Scale(domain=["Journée normale", "Journée malveillante"], range=["#2a78d6", "#d1495b"])),
    tooltip=[alt.Tooltip("date:T", format="%d/%m/%Y"), alt.Tooltip("final:Q", format=".3f"),
             alt.Tooltip("xgboost:Q", format=".3f"), alt.Tooltip("lstm:Q", format=".3f"), "statut", "alerte"],
)
rule = alt.Chart(pd.DataFrame({"seuil": [threshold]})).mark_rule(strokeDash=[6, 4], color="#e9a23b").encode(y="seuil:Q")
st.altair_chart(line + points + rule, width="stretch")
st.caption("Ligne pointillée : seuil d'alerte. Points rouges : journées réellement malveillantes (vérité terrain CERT).")

alerts = replayed[replayed["alerte"]].sort_values("date", ascending=False)
st.markdown(f"**Alertes de {user}** ({len(alerts)})")
st.dataframe(
    fr_table(alerts[["date", "final", "statut"]]),
    column_config={
        "date": st.column_config.DateColumn("Date", format="DD/MM/YYYY"),
        "final": st.column_config.ProgressColumn("Score final", min_value=0.0, max_value=1.0, format="%.3f"),
        "statut": "Vérité terrain",
    },
    hide_index=True,
    width="stretch",
)
