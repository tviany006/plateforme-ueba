"""Explicabilité : contributions SHAP et matrices de confusion du meilleur modèle de chaque famille."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import altair as alt
import streamlit as st

from app.components.cards import render_info_box, render_kpi_card
from app.components.final_results import FEATURE_SET_LABELS, MAIN_FEATURE_SET, confusion_best, model_display, shap_best
from app.components.formatting import download_figure, download_table, fr
from app.components.navigation import render_page_header
from app.theme import COLOR_ERROR, COLOR_PRIMARY, COLOR_SUCCESS, COLOR_WARNING

FIGURES = Path(__file__).resolve().parents[2] / "memoire" / "figures"

render_page_header(
    "Explicabilité des modèles",
    "Quelles variables pèsent dans les décisions du meilleur modèle de chaque famille ?",
    icon="explain",
)

feature_set = st.segmented_control(
    "Jeu de variables",
    options=list(FEATURE_SET_LABELS),
    format_func=FEATURE_SET_LABELS.get,
    default=MAIN_FEATURE_SET,
    required=True,
    key="explain_feature_set",
)
shap = shap_best(feature_set)
confusion = confusion_best(feature_set)
if shap.empty:
    st.warning(f"Résultats absents. Lancez `python -m experiments.run_confusion_shap --feature-set {feature_set}`.")
    st.stop()

render_info_box(
    title="Méthode",
    text=(
        "Meilleur modèle de chaque famille (AUC-PR moyenne sur 10 graines), réentraîné avec la graine 42 et "
        "sa configuration Optuna. SHAP exact (TreeExplainer) pour XGBoost et Random Forest ; KernelExplainer "
        "pour les réseaux de neurones, sur toutes les journées malveillantes du test et autant de journées "
        "normales tirées au hasard. Pour LSTM et GRU, les contributions des jours de la fenêtre sont sommées "
        "par variable. En orange : variables de volume web, artefact du générateur CERT "
        "(<code>results/web_volume_audit.md</code>)."
    ),
    type_="info",
)

# ML classique d'abord, puis Deep Learning.
models = list(
    shap.drop_duplicates("model").sort_values("family", ascending=False)["model"]
)
columns = st.columns(len(models))
for column, model in zip(columns, models):
    sub = shap[shap["model"].eq(model)].sort_values("share", ascending=False)
    family = sub["family"].iloc[0]
    web_share = sub.loc[sub["volume_web"], "share"].sum()
    with column:
        st.markdown(f"**{model_display(model)}** · {'ML classique' if family == 'ml_classique' else 'Deep Learning'}")
        render_kpi_card(
            "Part du volume web dans les |SHAP|", f"{fr(100 * web_share, 0)} %",
            COLOR_WARNING if web_share > 0.1 else COLOR_SUCCESS,
        )
        top = sub.head(12).assign(type=lambda f: f["volume_web"].map({True: "Volume web", False: "Autre variable"}))
        st.altair_chart(
            alt.Chart(top).mark_bar().encode(
                x=alt.X("share:Q", title="Part de la somme des |SHAP| moyens", axis=alt.Axis(format="%")),
                y=alt.Y("variable:N", sort="-x", title=None),
                color=alt.Color("type:N", title=None,
                                scale=alt.Scale(domain=["Autre variable", "Volume web"], range=["#2a78d6", "#eb6834"])),
                tooltip=["variable", alt.Tooltip("share:Q", format=".1%"),
                         alt.Tooltip("mean_abs_shap_positives:Q", format=".3f", title="|SHAP| moyen (positifs)")],
            ),
            width="stretch",
        )

download_table(shap, f"shap_{feature_set}")
download_figure(FIGURES / f"shap_best_by_family_{feature_set}.png")

st.markdown("---")
st.subheader("Matrices de confusion sur le test")
if confusion.empty:
    st.info("Matrices absentes.")
else:
    st.caption("Seuils fixés sur la validation : F2 maximal, ou 1 % de faux positifs.")
    for model in models:
        rows = confusion[confusion["model"].eq(model)]
        st.markdown(f"**{model_display(model)}**")
        cols = st.columns(len(rows))
        for col, row in zip(cols, rows.itertuples(index=False)):
            with col:
                st.caption(row.threshold)
                k1, k2 = st.columns(2)
                with k1:
                    render_kpi_card("Vrais positifs", f"{row.TP}", COLOR_SUCCESS)
                    render_kpi_card("Faux négatifs", f"{row.FN}", COLOR_ERROR)
                with k2:
                    render_kpi_card("Faux positifs", f"{row.FP:,}".replace(",", " "), COLOR_WARNING)
                    render_kpi_card("Vrais négatifs", f"{row.TN:,}".replace(",", " "), COLOR_PRIMARY)

download_figure(FIGURES / f"confusion_best_by_family_{feature_set}.png")

st.caption(
    f"Sources : `results/shap_best_{feature_set}.parquet` et `results/confusion_best_{feature_set}.parquet`, "
    "générés par `experiments/run_confusion_shap.py`."
)
