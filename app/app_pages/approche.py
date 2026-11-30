"""L'approche proposée : architecture de bout en bout et une journée vue par l'analyste.

Lit `results/approche_ueba.json` (seuils fixés sur la validation, produit par
`python -m experiments.entrainer_approche`) et la file d'alertes la plus récente de
`results/alertes/` (produite par `python -m experiments.alertes_du_jour`).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import altair as alt
import pandas as pd
import streamlit as st

from app.components.cards import render_kpi_card
from app.components.final_results import final_model_composition, final_scores
from app.components.formatting import fr, fr_table, pluriel
from app.components.navigation import render_page_header
from app.theme import COLOR_ERROR, COLOR_PRIMARY, COLOR_WARNING
from src.config import RESULTS_DIR

render_page_header(
    "L'approche proposée",
    "Des journaux d'activité à la file d'alertes expliquées que reçoit l'analyste.",
    icon="models",
)

LEVEL_COLORS = {"critique": COLOR_ERROR, "élevée": COLOR_WARNING, "à surveiller": COLOR_PRIMARY}

config_path = RESULTS_DIR / "approche_ueba.json"
if not config_path.exists():
    st.warning("Approche non entraînée. Lancez `python -m experiments.entrainer_approche`.")
    st.stop()
config = json.loads(config_path.read_text(encoding="utf-8"))
levels = config["niveaux"]

# --- Architecture -----------------------------------------------------------
st.subheader("Architecture de l'approche")
level_text = "\\n".join(f"{lv['niveau']} : {fr(lv['tfp_vise'] * 100, 1)} % de FP" for lv in levels)
st.graphviz_chart(
    f"""
    digraph {{
      rankdir=TB; nodesep=0.5; ranksep=0.45;
      node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=12, color="#1F2937", width=2.4];
      edge [color="#4B5563"];
      {{ rank=same; logs; day; ind; model; }}
      {{ rank=same; score; level; alert; soc; }}
      logs [label="Journaux d'activité\\nconnexions · USB · web\\ncourriels · fichiers · annuaire", fillcolor="#DCE8F8"];
      day [label="Agrégation\\npar journée-utilisateur", fillcolor="#DCE8F8"];
      ind [label="Indicateurs comportementaux\\n{config['n_variables']} variables\\nprofil personnel · horaires\\npairs · contenu", fillcolor="#D5F0E3"];
      model [label="Modèle : {final_model_composition()}\\nchoisi sur la validation\\nparmi 4 candidats · {len(config['seeds'])} graines", fillcolor="#F3E1F7"];
      score [label="Score de risque\\nrang par rapport\\naux journées de validation", fillcolor="#FFF1D6"];
      level [label="Niveau de priorité\\n{level_text}", fillcolor="#FFF1D6"];
      alert [label="Alerte expliquée\\n3 variables principales\\n(valeurs de Shapley)", fillcolor="#FDE0DC"];
      soc [label="Analyste SOC\\ninvestigation", fillcolor="#FDE0DC"];
      logs -> day -> ind -> model -> score -> level -> alert -> soc;
    }}
    """,
    width="stretch",
)
st.caption(
    "Aucune étape n'utilise d'information postérieure au jour évalué : les profils sont historiques et cumulatifs, "
    "le modèle et les seuils sont fixés sur les périodes d'entraînement et de validation. L'outil est réutilisable "
    "en Python (`src/approche_ueba.py`)."
)

cols = st.columns(len(levels))
for col, lv in zip(cols, levels):
    with col:
        render_kpi_card(
            f"Niveau « {lv['niveau']} »", f"score ≥ {fr(lv['seuil'], 4)}",
            accent_color=LEVEL_COLORS.get(lv["niveau"], COLOR_PRIMARY),
            help_text=f"Seuil donnant {fr(lv['tfp_vise'] * 100, 1)} % de faux positifs sur la validation.",
        )
control = config.get("controle", {})
if control:
    st.caption(
        f"Contrôle, en lecture seule : AUC-PR de validation {fr(control['auc_pr_validation'])}, du test "
        f"{fr(control['auc_pr_test'])} ; au niveau « élevée », {fr(control['tfp_test_seuil_1pct'] * 100, 2)} % de "
        f"faux positifs et un rappel de {fr(control['rappel_test_seuil_1pct'])} au test."
    )

# --- Une journée vue par l'analyste -------------------------------------------
st.markdown("---")
st.subheader("Une journée vue par l'analyste")
queues = sorted(p for p in (RESULTS_DIR / "alertes").glob("alertes_*.csv") if not p.stem.endswith("_detail"))
if not queues:
    st.info("Aucune file d'alertes. Lancez `python -m experiments.alertes_du_jour --date 2011-02-14 --verite`.")
    st.stop()
queue_path = st.selectbox("Journée", queues, index=len(queues) - 1, format_func=lambda p: p.stem.removeprefix("alertes_"))
queue = pd.read_csv(queue_path, encoding="utf-8-sig")
summary_path = queue_path.with_suffix(".json")
summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
detail_path = queue_path.with_name(f"{queue_path.stem}_detail.csv")
detail = pd.read_csv(detail_path, encoding="utf-8-sig") if detail_path.exists() else pd.DataFrame()

active = summary.get("employes_actifs")
st.markdown(
    (f"Sur **{active} employés actifs**, " if active else "")
    + f"l'approche lève **{pluriel(len(queue), 'alerte')}** au niveau « {summary.get('niveau_min', 'élevée')} » ou plus, "
    "classées par priorité puis par score."
)
truth_col = "étiquette CERT"
show_truth = truth_col in queue and st.toggle(
    "Afficher la vérité terrain CERT (démonstration : l'analyste ne la connaît pas)", value=False)
view = queue.drop(columns=[] if show_truth else [truth_col], errors="ignore").rename(
    columns={"user": "Utilisateur", "date": "Date", "score": "Score", "niveau": "Niveau",
             "variables": "Pourquoi cette alerte ?", truth_col: "Étiquette CERT"})
st.dataframe(fr_table(view), hide_index=True, width="stretch")
if show_truth:
    hits = int(queue[truth_col].eq("malveillante").sum())
    st.caption(f"{hits} alerte{'s' if hits > 1 else ''} sur {len(queue)} {'portent' if hits > 1 else 'porte'} sur une journée malveillante d'après CERT.")

# --- Une alerte suivie de bout en bout ------------------------------------------
st.markdown("---")
st.subheader("Une alerte suivie de bout en bout")
user = st.selectbox("Alerte", queue["user"].tolist(),
                    format_func=lambda u: f"{u} — niveau {queue.set_index('user').loc[u, 'niveau']}")
row = queue[queue["user"].eq(user)].iloc[0]
date = pd.Timestamp(row["date"])
st.markdown(f"**{user}**, le {date:%d/%m/%Y} : score {fr(row['score'], 4)}, niveau **{row['niveau']}**.")

mine = detail[detail["user"].eq(user)].sort_values("rang") if not detail.empty else detail
if mine.empty:
    st.info("Détail de l'explication absent. Relancez `python -m experiments.alertes_du_jour`.")
    st.stop()
st.dataframe(
    fr_table(mine[["rang", "libelle", "valeur", "contribution"]].rename(columns={
        "rang": "Rang", "libelle": "Indicateur", "valeur": "Valeur ce jour-là", "contribution": "Contribution au score"})),
    hide_index=True, width="stretch",
)
st.caption("La contribution est la valeur de Shapley de l'indicateur (échelle du score brut de XGBoost) : plus elle "
           "est grande, plus l'indicateur pousse la journée vers l'alerte.")

scores = final_scores()
history = scores[scores["user"].eq(user)].assign(date=lambda f: pd.to_datetime(f["date"])).sort_values("date")
if not history.empty:
    threshold = float(scores["threshold_fpr_0.01"].iloc[0])
    history = history.assign(jour=lambda f: f["label"].map({1: "Journée malveillante (CERT)", 0: "Journée normale"}))
    st.markdown("**Score de l'employé jour après jour sur la période de test**")
    line = alt.Chart(history).mark_line(color=COLOR_PRIMARY).encode(
        x=alt.X("date:T", title=None, axis=alt.Axis(format="%d/%m")),
        y=alt.Y("final:Q", title="Score", scale=alt.Scale(zero=False)))
    points = alt.Chart(history).mark_circle(size=45).encode(
        x="date:T", y="final:Q",
        color=alt.Color("jour:N", title=None, legend=alt.Legend(orient="bottom", labelLimit=0), scale=alt.Scale(
            domain=["Journée normale", "Journée malveillante (CERT)"], range=[COLOR_PRIMARY, COLOR_ERROR])),
        tooltip=[alt.Tooltip("date:T", format="%d/%m/%Y"), alt.Tooltip("final:Q", title="Score", format=".4f"), "jour"])
    rule = alt.Chart(pd.DataFrame({"seuil": [threshold]})).mark_rule(strokeDash=[5, 4], color=COLOR_WARNING).encode(
        y="seuil:Q")
    day_rule = alt.Chart(pd.DataFrame({"date": [date]})).mark_rule(strokeDash=[2, 3], color=COLOR_ERROR).encode(
        x="date:T")
    st.altair_chart((line + points + rule + day_rule).properties(height=240), width="stretch")
    st.caption(
        "Ligne orange : seuil de 1 % de faux positifs fixé sur la validation ; ligne rouge : jour de l'alerte. "
        "Les contributions disent ce qui pèse dans le score de XGBoost, qui combine plusieurs indicateurs : une "
        "variable très contributive n'est pas forcément anormale à elle seule. L'analyste part de ces pistes "
        "pour ouvrir l'investigation (machines, fichiers, destinataires)."
    )
