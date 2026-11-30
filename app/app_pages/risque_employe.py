"""Niveau employé : risque cumulé sur les dernières journées et charge réelle de l'analyste."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import altair as alt
import pandas as pd
import streamlit as st

from app.components.cards import render_info_box, render_kpi_card
from app.components.formatting import download_table, fr, fr_table
from app.components.navigation import render_page_header
from app.theme import COLOR_ERROR, COLOR_PRIMARY, COLOR_SECONDARY, COLOR_SUCCESS, COLOR_WARNING
from src.config import RESULTS_DIR

BUDGET = 5

render_page_header(
    "Risque par employé",
    "Au lieu d'alerter sur une journée isolée, on suit le risque de chaque employé sur ses dernières journées "
    "actives, puis on mesure la charge réelle que cela représente pour l'analyste.",
    icon="trend",
)


@st.cache_data(show_spinner=False)
def _charger() -> tuple[pd.DataFrame, pd.DataFrame]:
    res = pd.read_parquet(RESULTS_DIR / "risque_employe.parquet")
    chemin = RESULTS_DIR / "risque_employe_scores.parquet"
    scores = pd.read_parquet(chemin) if chemin.exists() else pd.DataFrame()
    if not scores.empty:
        scores["date"] = pd.to_datetime(scores["date"])
    return res, scores


if not (RESULTS_DIR / "risque_employe.parquet").exists():
    st.warning("Résultats absents. Lancez `python -m experiments.run_risque_employe`.")
    st.stop()

res, scores = _charger()
test = res[res["partition"].eq("test")]
val = res[res["partition"].eq("validation")]
emp = test[test["niveau"].eq("employé")]
agregation, k = emp["agregation"].iloc[0], int(emp["k"].iloc[0])
t5 = test[test["budget"].eq(BUDGET)].set_index("niveau")
j5, e5 = t5.loc["journée"], t5.loc["employé"]

render_info_box(
    f"Chaque jour, le risque d'un employé est le <b>{agregation}</b> de ses scores journaliers sur ses "
    f"<b>{k} dernières journées actives</b> (jour courant compris, jamais de jour futur). L'analyste reçoit "
    f"chaque matin les {BUDGET} employés au plus fort risque. Une alerte sur un employé déjà alerté dans les "
    "7 jours précédents complète l'enquête en cours au lieu d'en ouvrir une nouvelle. L'agrégation et la "
    "fenêtre ont été choisies sur la validation ; les chiffres ci-dessous sont ceux du test.",
    title="Principe",
)

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card("Nouvelles enquêtes par jour", f"{fr(j5['enquetes_par_jour'], 2)} → {fr(e5['enquetes_par_jour'], 2)}",
                    COLOR_PRIMARY, help_text=f"Journée → employé · budget {BUDGET}")
with k2:
    render_kpi_card("Employés à examiner sur le test",
                    f"{int(j5['employes_distincts'])} → {int(e5['employes_distincts'])}", COLOR_SECONDARY,
                    help_text="Employés distincts alertés au moins une fois")
with k3:
    render_kpi_card("Initiés détectés", f"{int(j5['inities_detectes'])}/{int(j5['inities'])} → "
                    f"{int(e5['inities_detectes'])}/{int(e5['inities'])}", COLOR_SUCCESS,
                    help_text="Au moins une alerte sur une journée malveillante")
with k4:
    render_kpi_card("Précision par enquête", f"{fr(j5['precision_enquete'], 3)} → {fr(e5['precision_enquete'], 3)}",
                    COLOR_WARNING, help_text="Part des enquêtes ouvertes sur un initié")

st.caption("Source : `results/risque_employe.parquet` (généré par `python -m experiments.run_risque_employe`).")

st.markdown("---")
st.subheader("1. Charge de l'analyste selon le budget")
graph = test.assign(niveau=test["niveau"].map({"journée": "Niveau journée", "employé": "Niveau employé"}))
barres = alt.Chart(graph).mark_bar().encode(
    x=alt.X("budget:O", title="Budget (taille de la file quotidienne)", axis=alt.Axis(labelAngle=0)),
    xOffset=alt.XOffset("niveau:N"),
    y=alt.Y("enquetes_par_jour:Q", title="Nouvelles enquêtes par jour"),
    color=alt.Color("niveau:N", title=None,
                    scale=alt.Scale(domain=["Niveau journée", "Niveau employé"], range=[COLOR_WARNING, COLOR_PRIMARY])),
    tooltip=[alt.Tooltip("niveau:N", title="Niveau"), alt.Tooltip("budget:O", title="Budget"),
             alt.Tooltip("enquetes_par_jour:Q", title="Enquêtes/jour", format=".2f"),
             alt.Tooltip("inities_detectes:Q", title="Initiés détectés")],
).properties(height=320)
st.altair_chart(barres, use_container_width=True)
b2 = test[test["budget"].eq(2)].set_index("niveau")
st.markdown(
    f"À budget {BUDGET} et 10, le niveau employé ouvre environ un tiers d'enquêtes en moins pour le même nombre "
    "d'initiés détectés. **Limite** : à budget 2, il ne détecte plus que "
    f"{int(b2.loc['employé', 'inities_detectes'])} initiés sur {int(b2.loc['employé', 'inities'])}, contre "
    f"{int(b2.loc['journée', 'inities_detectes'])} au niveau journée. L'AUC-PR journalière baisse aussi "
    f"({fr(j5['auc_pr'])} → {fr(e5['auc_pr'])}) : le risque cumulé ne vise pas la journée malveillante, "
    "mais l'employé. La signification statistique du gain de charge n'a pas été testée."
)

st.subheader("2. Comparaison détaillée au test")
noms = {"niveau": "Niveau", "agregation": "Agrégation", "k": "Fenêtre", "budget": "Budget",
        "enquetes_par_jour": "Enquêtes/jour", "employes_distincts": "Employés distincts",
        "inities_detectes": "Initiés détectés", "precision_enquete": "Précision enquête",
        "precision_journee": "Précision journée", "rappel_journees": "Rappel journées",
        "delai_median_jours": "Délai médian (j)", "auc_pr": "AUC-PR"}
table = test[list(noms)].rename(columns=noms)
st.dataframe(fr_table(table, integers=("Fenêtre", "Budget", "Employés distincts", "Initiés détectés")),
             hide_index=True, use_container_width=True)
download_table(table, "risque_employe_test.csv")

with st.expander("Grille de validation (choix de l'agrégation et de la fenêtre)"):
    st.markdown("Règle fixée avant de lire le test : le plus d'initiés détectés, puis la meilleure précision "
                "par employé, puis le meilleur rappel des journées malveillantes.")
    cols = {**noms, "precision_employe": "Précision employé"}
    grille = val[[c for c in cols if c in val.columns]].rename(columns=cols)
    st.dataframe(fr_table(grille, integers=("Fenêtre", "Budget", "Employés distincts", "Initiés détectés")),
                 hide_index=True, use_container_width=True)

if scores.empty:
    st.info("Scores du test absents : relancez `python -m experiments.run_risque_employe`.")
    st.stop()

st.markdown("---")
st.subheader("3. File du jour (démonstration sur le test)")
dates = sorted(scores["date"].dt.date.unique())
mal = scores[scores["label"].eq(1)]["date"].dt.date
defaut = mal.iloc[0] if len(mal) else dates[0]
jour = st.select_slider("Jour", options=dates, value=defaut, format_func=lambda d: d.strftime("%d/%m/%Y"),
                        key="risque_jour")
du_jour = scores[scores["date"].dt.date.eq(jour)].sort_values("risque", ascending=False).head(BUDGET)
file_ = du_jour.assign(
    rang=range(1, len(du_jour) + 1),
    verite=du_jour["label"].map({1: "malveillante", 0: "normale"}),
)[["rang", "user", "risque", "score", "verite"]].rename(columns={
    "rang": "Rang", "user": "Employé", "risque": "Risque cumulé", "score": "Score du jour",
    "verite": "Journée (vérité terrain)"})
st.dataframe(fr_table(file_, integers=("Rang",)), hide_index=True, use_container_width=True)
st.caption("La colonne « vérité terrain » n'existe pas en exploitation : elle sert seulement à la démonstration.")

st.subheader("4. Évolution du risque d'un employé")
inities = sorted(scores.loc[scores["label"].eq(1), "user"].unique())
autres = sorted(set(scores["user"]) - set(inities))
user = st.selectbox("Employé", inities + autres, key="risque_user",
                    format_func=lambda u: f"{u} (initié)" if u in inities else u)
serie = scores[scores["user"].eq(user)].sort_values("date")
long = serie.melt(id_vars=["date", "label"], value_vars=["risque", "score"], var_name="courbe", value_name="valeur")
long["courbe"] = long["courbe"].map({"risque": "Risque cumulé", "score": "Score du jour"})
lignes = alt.Chart(long).mark_line(point=False).encode(
    x=alt.X("date:T", title="Date", axis=alt.Axis(format="%d/%m/%Y")),
    y=alt.Y("valeur:Q", title="Rang centile", scale=alt.Scale(domain=[0, 1])),
    color=alt.Color("courbe:N", title=None,
                    scale=alt.Scale(domain=["Risque cumulé", "Score du jour"], range=[COLOR_PRIMARY, COLOR_SECONDARY])),
    tooltip=[alt.Tooltip("date:T", format="%d/%m/%Y"), "courbe:N", alt.Tooltip("valeur:Q", format=".3f")],
)
points = alt.Chart(serie[serie["label"].eq(1)]).mark_point(shape="triangle-up", size=90, filled=True,
                                                          color=COLOR_ERROR).encode(
    x="date:T", y="risque:Q", tooltip=[alt.Tooltip("date:T", format="%d/%m/%Y", title="Journée malveillante")])
st.altair_chart((lignes + points).properties(height=320), use_container_width=True)
st.caption("Triangles rouges : journées malveillantes. Source : `results/risque_employe_scores.parquet`.")
