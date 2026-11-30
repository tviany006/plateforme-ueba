"""Console d'audit : file d'alertes du modèle final sur le test."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from app.components.formatting import download_table, fr, fr_table
from app.components.navigation import render_page_header
from app.components.cards import render_kpi_card
from app.components.final_results import MAIN_FEATURE_SET, final_scores
from app.theme import COLOR_ERROR, COLOR_PRIMARY, COLOR_SUCCESS, COLOR_WARNING

render_page_header(
    "Console d'audit SOC",
    "File d'alertes du modèle final sur la période de test, au taux de faux positifs choisi.",
    icon="audit",
)

scores = final_scores()
if scores.empty:
    st.warning("Scores absents. Lancez `python -m experiments.run_final_model_eval --feature-set ueba_robust`.")
    st.stop()

FPR_OPTIONS = {0.005: "0,5 %", 0.01: "1 %", 0.02: "2 %", 0.05: "5 %"}
dates = pd.to_datetime(scores["date"])

with st.container(border=True):
    c1, c2, c3 = st.columns([1.3, 1.6, 1])
    fpr = c1.segmented_control(
        "Taux de faux positifs visé", options=list(FPR_OPTIONS), format_func=FPR_OPTIONS.get,
        default=0.01, required=True, key="audit_fpr",
        help="Seuil fixé sur les journées normales de la validation.",
    )
    period = c2.slider(
        "Période", min_value=dates.min().date(), max_value=dates.max().date(),
        value=(dates.min().date(), dates.max().date()), format="DD/MM/YYYY", key="audit_period",
    )
    show_truth = c3.toggle("Afficher la vérité terrain", value=True, key="audit_truth",
                           help="Un analyste ne la connaît pas : elle sert ici à évaluer la file.")

threshold = float(scores[f"threshold_fpr_{fpr:g}"].iloc[0])
in_period = scores[(dates.dt.date >= period[0]) & (dates.dt.date <= period[1])]
alerts = in_period[in_period["final"] >= threshold].sort_values(["date", "final"], ascending=[False, False])
n_days = in_period["date"].nunique()
true_alerts = int(alerts["label"].sum())
insiders = in_period.loc[in_period["label"].eq(1), "user"].unique()
detected = alerts.loc[alerts["label"].eq(1), "user"].unique()

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card("Alertes", f"{len(alerts)}", COLOR_PRIMARY, help_text=f"Sur {n_days} jours")
with k2:
    render_kpi_card("Alertes par jour", f"{fr(len(alerts) / max(n_days, 1), 1)}", COLOR_WARNING)
with k3:
    if show_truth:
        render_kpi_card("Précision", f"{fr(100 * true_alerts / max(len(alerts), 1), 0)} %", COLOR_SUCCESS,
                        help_text="Part des alertes qui sont de vraies journées malveillantes")
    else:
        render_kpi_card("Précision", "masquée", COLOR_SUCCESS, help_text="Vérité terrain masquée, comme pour un analyste")
with k4:
    if show_truth:
        render_kpi_card("Initiés détectés", f"{len(detected)} / {len(insiders)}", COLOR_ERROR,
                        help_text="Initiés de la période ayant au moins une alerte sur une journée malveillante")
    else:
        render_kpi_card("Employés alertés", f"{alerts['user'].nunique()}", COLOR_ERROR,
                        help_text="Employés ayant reçu au moins une alerte sur la période")

if show_truth:
    per_day = (
        alerts.assign(type=alerts["label"].map({1: "Vraie alerte", 0: "Fausse alerte"}))
        .groupby(["date", "type"]).size().rename("alertes").reset_index()
    )
    color = alt.Color("type:N", title=None,
                      scale=alt.Scale(domain=["Fausse alerte", "Vraie alerte"], range=["#8B95A7", "#E69F00"]))
else:
    per_day = alerts.assign(type="Alerte").groupby(["date", "type"]).size().rename("alertes").reset_index()
    color = alt.Color("type:N", title=None, scale=alt.Scale(domain=["Alerte"], range=["#0072B2"]))
st.markdown("**Volume d'alertes par jour**")
st.altair_chart(
    alt.Chart(per_day).mark_bar().encode(
        x=alt.X("date:T", title=None, axis=alt.Axis(format="%d/%m")),
        y=alt.Y("alertes:Q", title="Alertes"),
        color=color,
        tooltip=[alt.Tooltip("date:T", format="%d/%m/%Y"), "type", "alertes"],
    ),
    width="stretch",
)

# Priorité : seuils fixés sur la validation (taux de faux positifs visés de 0,5 % et 1 %).
thr_critique = float(scores["threshold_fpr_0.005"].iloc[0])
thr_haute = float(scores["threshold_fpr_0.01"].iloc[0])
queue = alerts.assign(
    priorite=pd.cut(alerts["final"], bins=[-np.inf, thr_haute, thr_critique, np.inf], right=False,
                    labels=["Au-dessus du seuil choisi", "Élevée", "Très élevée"]),
    verite=alerts["label"].map({1: "Malveillante", 0: "Normale"}),
)
columns = ["date", "user", "final", "priorite"] + (["verite"] if show_truth else [])
st.markdown(f"**File d'alertes** ({len(queue)})")
st.dataframe(
    fr_table(queue[columns]),
    column_config={
        "date": st.column_config.DateColumn("Date", format="DD/MM/YYYY"),
        "user": "Utilisateur",
        "final": st.column_config.ProgressColumn("Score final", min_value=0.0, max_value=1.0, format="%.4f"),
        "priorite": st.column_config.TextColumn("Priorité", help="Très élevée : au-dessus du seuil de 0,5 % de faux positifs (validation) ; Élevée : au-dessus de 1 % ; sinon, au-dessus du seuil choisi. Les niveaux de l'outil (page « L'approche proposée ») sont fixés à 0,1 %, 1 % et 5 %."),
        "verite": "Vérité terrain",
    },
    hide_index=True,
    width="stretch",
)
download_table(queue[columns], f"file_alertes_tfp_{fpr:g}")
st.caption(
    f"Source : `results/final_model_scores_{MAIN_FEATURE_SET}.parquet`. Score du modèle final (XGBoost, choisi "
    "sur la validation) ; une alerte est un signal d'investigation, pas une preuve d'incident."
)
