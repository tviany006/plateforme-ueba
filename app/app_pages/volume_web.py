"""Artefact du volume web dans CERT r4.2 : constat, preuve et conséquences."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import altair as alt
import pandas as pd
import streamlit as st

from app.components.cards import render_kpi_card
from app.components.final_results import seed_stability, web_volume
from app.components.formatting import download_table, fr, fr_table
from app.components.navigation import render_page_header
from app.theme import COLOR_ERROR, COLOR_PRIMARY, COLOR_SUCCESS, COLOR_WARNING

render_page_header(
    "Artefact du volume web",
    "Dans CERT r4.2, le nombre de pages web visitées trahit les attaques pour une raison qui tient au générateur, "
    "pas au comportement.",
    icon="trend",
)

data = web_volume()
stability_frame, rules, shap = data["stability"], data["rules"], data["shap"]
if stability_frame.empty:
    st.warning("Résultats absents. Lancez `python -m experiments.run_web_volume_audit`.")
    st.stop()

test = stability_frame[stability_frame["partition"].eq("test")].set_index("journées")
normal_change = float(test.loc["normales", "part_n_http_change"])
malicious_change = float(test.loc["malveillantes (toutes)", "part_n_http_change"])
rule_auc = float(rules.loc[rules["score"].str.contains("changé"), "auc_pr"].iloc[0]) if not rules.empty else float("nan")
xgb = {fs: seed_stability(fs).set_index("model").loc["xgboost", "auc_pr_mean"]
       for fs in ("base", "base_robust", "ueba_robust") if not seed_stability(fs).empty}

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card("Volume web qui change · journées normales", fr(normal_change, 2, percent=True), COLOR_SUCCESS,
                    help_text="Par rapport à la veille, même utilisateur (test)")
with k2:
    render_kpi_card("Volume web qui change · journées malveillantes", fr(malicious_change, 0, percent=True), COLOR_ERROR,
                    help_text="Écart médian : +3 à +4 visites")
with k3:
    render_kpi_card("AUC-PR de la règle « le volume a changé »", fr(rule_auc), COLOR_WARNING,
                    help_text="Sans aucun apprentissage · hasard ≈ 0,003")
with k4:
    if "base" in xgb and "base_robust" in xgb:
        render_kpi_card("XGBoost avec → sans volume web", f"{fr(xgb['base'])} → {fr(xgb['base_robust'])}",
                        COLOR_PRIMARY, help_text="Jeu `base` puis `base_robust`, 10 graines")

st.markdown("---")
st.subheader("1. Le constat")
st.markdown(
    "Dans une vraie entreprise, le nombre de pages web consultées par un employé varie chaque jour. Dans CERT r4.2, "
    "le générateur attribue à chaque employé normal **un volume quasi fixe**, qui ne change que sur "
    f"{fr(normal_change, 2, percent=True)} des journées. Lors d'une attaque, il **ajoute** les quelques visites "
    f"liées au scénario, si bien que le volume change sur {fr(malicious_change, 0, percent=True)} des journées "
    "malveillantes. Un modèle peut donc repérer une attaque simplement parce que le compteur a bougé."
)
st.graphviz_chart(
    """
    digraph {
      rankdir=LR; node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=10, color="#1F2937"];
      gen [label="Générateur CERT", fillcolor="#E5E7EB"];
      normal [label="Employé normal
volume web quasi fixe
(change 0,4 % des jours)", fillcolor="#DCE8F8"];
      attack [label="Jour d'attaque
+ 3 à 4 visites ajoutées
(change 70 % des jours)", fillcolor="#FDE0DC"];
      model [label="Modèle : « le compteur a bougé »
= attaque probable", fillcolor="#FFF1D6"];
      gen -> normal; gen -> attack; normal -> model [style=dashed]; attack -> model;
    }
    """,
    width="stretch",
)
chart_data = stability_frame.assign(part=stability_frame["part_n_http_change"])
st.altair_chart(
    alt.Chart(chart_data).mark_bar().encode(
        x=alt.X("part:Q", title="Part des journées où le volume web change", axis=alt.Axis(format="%")),
        y=alt.Y("journées:N", title=None, sort=None, axis=alt.Axis(labelLimit=260)),
        color=alt.Color("journées:N", legend=None),
        row=alt.Row("partition:N", title=None, sort=["train", "validation", "test"]),
        tooltip=["partition", "journées", "n", alt.Tooltip("part:Q", format=".2%")],
    ).properties(height=110),
    width="stretch",
)
st.dataframe(fr_table(stability_frame, decimals=4, integers=("n",)), hide_index=True, width="stretch")
download_table(stability_frame, "volume_web_stabilite")

st.subheader("2. La preuve : une règle sans apprentissage")
st.markdown(
    "Si l'on classe les journées selon le seul fait que le volume web a changé par rapport à la veille, sans "
    "aucun modèle ni apprentissage, on obtient déjà une AUC-PR très supérieure au hasard."
)
if not rules.empty:
    st.dataframe(fr_table(rules, decimals=4), hide_index=True, width="stretch")

st.subheader("3. Les modèles s'appuient sur ce signal")
if not shap.empty:
    share = shap.groupby("feature_set").apply(
        lambda g: g.loc[g["volume_web"], "part_shap_positifs"].sum(), include_groups=False
    ).rename("part").reset_index()
    for row in share.itertuples(index=False):
        st.markdown(
            f"- XGBoost, jeu `{row.feature_set}` : les variables de volume web portent "
            f"**{fr(row.part, 0, percent=True)}** des contributions SHAP sur les journées malveillantes."
        )
st.markdown(
    "Les réseaux récurrents, eux, s'appuient très peu sur ce signal (environ 3 % des contributions SHAP du LSTM "
    "sur `base`, page « Explicabilité »). Ils perdent donc peu quand on le retire, contrairement à XGBoost."
)

st.subheader("4. Conséquence méthodologique")
st.markdown(
    "Le mémoire rapporte trois jeux de variables : `base` (comparable à la littérature, qui utilise aussi le "
    "volume web), `base_robust` (le même sans `n_http`) et `ueba_robust` (variables UEBA sans les quatre "
    "variables de volume web), qui fournit le **résultat principal**. Les scores obtenus avec le volume web "
    "surestiment ce qu'un tel système détecterait dans une vraie entreprise."
)
if xgb:
    st.dataframe(
        fr_table(pd.DataFrame({"Jeu": list(xgb), "AUC-PR XGBoost (10 graines)": list(xgb.values())})),
        hide_index=True, width="stretch",
    )
st.caption("Source : `results/web_volume_audit.md`, généré par `experiments/run_web_volume_audit.py`.")
