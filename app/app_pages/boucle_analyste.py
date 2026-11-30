"""Boucle de retour de l'analyste : le modèle apprend des journées que l'analyste examine."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import altair as alt
import pandas as pd
import streamlit as st
from sklearn.metrics import average_precision_score

from app.components.cards import render_info_box, render_kpi_card
from app.components.final_results import markdown_table
from app.components.formatting import download_table, fr, fr_table
from app.components.navigation import render_page_header
from app.theme import COLOR_ERROR, COLOR_PRIMARY, COLOR_SUCCESS, COLOR_WARNING
from src.config import RESULTS_DIR

render_page_header(
    "Retour de l'analyste",
    "Chaque jour, l'analyste examine les journées de la file et confirme ou infirme l'alerte ; le modèle est "
    "réentraîné chaque semaine avec ces réponses.",
    icon="live",
)

FIGE, MAJ = "1. XGBoost figé", "2. XGBoost mis à jour"


@st.cache_data(show_spinner=False)
def _charger() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    res = pd.read_parquet(RESULTS_DIR / "boucle_analyste.parquet")
    chemin = RESULTS_DIR / "boucle_analyste_scores.parquet"
    hebdo = pd.DataFrame()
    if chemin.exists():
        s = pd.read_parquet(chemin)
        s = s[s["scenario"].isin([FIGE, MAJ])]
        hebdo = (s.groupby(["scenario", "periode"])
                 .apply(lambda g: pd.Series({
                     "debut": pd.to_datetime(g["date"]).min(),
                     "auc_pr": average_precision_score(g["label"], g["score"]) if g["label"].any() else float("nan"),
                     "positifs": int(g["label"].sum())}), include_groups=False)
                 .reset_index())
    froid = pd.read_parquet(RESULTS_DIR / "demarrage_froid.parquet") if (RESULTS_DIR / "demarrage_froid.parquet").exists() \
        else pd.DataFrame()
    return (res, hebdo, markdown_table("boucle_analyste.md", "Tests appariés"), froid,
            markdown_table("demarrage_froid.md", "Test apparié"))


if not (RESULTS_DIR / "boucle_analyste.parquet").exists():
    st.warning("Résultats absents. Lancez `python -m experiments.run_boucle_analyste`.")
    st.stop()

res, hebdo, tests, froid, tests_froid = _charger()
r = res.set_index("scenario")

render_info_box(
    "La simulation rejoue la période de test jour par jour. Chaque jour, l'analyste reçoit les 5 journées au plus "
    "fort score et apprend, <b>pour celles-là seulement</b>, si elles sont malveillantes. Ces réponses s'ajoutent "
    "aux données d'apprentissage et XGBoost est réentraîné tous les 7 jours. Chaque journée est notée par le "
    "modèle disponible ce jour-là : aucune étiquette future n'est utilisée.",
    title="Principe",
)

ligne_tous = tests[tests["portee"].eq("toutes les journées") & tests["comparaison"].str.startswith("2.")] \
    if not tests.empty else pd.DataFrame()
k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card("AUC-PR · modèle figé", fr(r.loc[FIGE, "auc_pr"]), COLOR_WARNING, help_text="Jamais réentraîné")
with k2:
    render_kpi_card("AUC-PR · modèle mis à jour", fr(r.loc[MAJ, "auc_pr"]), COLOR_PRIMARY,
                    help_text=f"{int(r.loc[MAJ, 'reentrainements'])} réentraînements hebdomadaires")
with k3:
    if not ligne_tous.empty:
        t = ligne_tous.iloc[0]
        render_kpi_card("Écart (mis à jour − figé)", f"{'+' if t['ecart_auc_pr'] >= 0 else ''}{fr(t['ecart_auc_pr'], 3)}",
                        COLOR_SUCCESS, help_text=f"IC 95 % [{fr(t['ic_bas'], 3)} ; {fr(t['ic_haut'], 3)}] · p = {fr(t['p'], 3)}")
with k4:
    if not froid.empty:
        f = froid[froid["partition"].eq("test")].iloc[0]
        render_kpi_card("Démarrage sans incident connu", f"{int(f['inities_detectes'])}/{int(f['inities'])} initiés",
                        COLOR_ERROR, help_text=f"AUC-PR {fr(f['auc_pr'], 3)} · pas mieux qu'Isolation Forest seule")

st.caption("Sources : `results/boucle_analyste.parquet`, `results/boucle_analyste.md`, `results/demarrage_froid.parquet`.")

st.markdown("---")
st.subheader("1. Les quatre scénarios")
noms = {"scenario": "Scénario", "reentrainements": "Réentraînements", "auc_pr": "AUC-PR",
        "auc_pr_non_confirmes": "AUC-PR (initiés non confirmés)", "inities_detectes": "Initiés détectés",
        "inities": "Initiés", "rappel_journees": "Rappel journées", "precision_journee": "Précision journée",
        "delai_median_jours": "Délai médian (j)", "enquetes_par_jour": "Enquêtes/jour",
        "precision_enquete": "Précision enquête"}
table = res[list(noms)].rename(columns=noms)
st.dataframe(fr_table(table, decimals=4, integers=("Réentraînements", "Initiés détectés", "Initiés")),
             hide_index=True, use_container_width=True)
download_table(table, "boucle_analyste.csv")

st.subheader("2. Le gain est-il réel ?")
if not tests.empty:
    t = tests.rename(columns={"comparaison": "Comparaison", "portee": "Portée", "ecart_auc_pr": "Écart d'AUC-PR",
                              "ic_bas": "IC 95 % bas", "ic_haut": "IC 95 % haut", "p": "p"})
    st.dataframe(fr_table(t, decimals=4), hide_index=True, use_container_width=True)
st.markdown(
    "Sur l'ensemble des journées, la mise à jour apporte un gain **petit mais significatif** (l'intervalle ne "
    "contient pas 0). Ce gain vient surtout d'initiés déjà démasqués, que le modèle redétecte mieux. Sur les "
    "**initiés non encore confirmés** (ceux qui comptent pour l'analyste), l'écart n'est **pas significatif**. "
    "Test : bootstrap apparié sur les utilisateurs, 1 000 tirages."
)

if not hebdo.empty:
    st.subheader("3. AUC-PR semaine par semaine")
    hebdo = hebdo.assign(scenario=hebdo["scenario"].map({FIGE: "Figé", MAJ: "Mis à jour"}))
    courbe = alt.Chart(hebdo.dropna(subset=["auc_pr"])).mark_line(point=True).encode(
        x=alt.X("debut:T", title="Début de la semaine", axis=alt.Axis(format="%d/%m/%Y")),
        y=alt.Y("auc_pr:Q", title="AUC-PR de la semaine"),
        color=alt.Color("scenario:N", title=None,
                        scale=alt.Scale(domain=["Figé", "Mis à jour"], range=[COLOR_WARNING, COLOR_PRIMARY])),
        tooltip=[alt.Tooltip("debut:T", format="%d/%m/%Y", title="Semaine"), "scenario:N",
                 alt.Tooltip("auc_pr:Q", format=".3f", title="AUC-PR"),
                 alt.Tooltip("positifs:Q", title="Journées malveillantes")],
    ).properties(height=320)
    st.altair_chart(courbe, use_container_width=True)
    st.caption("Semaines sans journée malveillante omises. Calculé depuis `results/boucle_analyste_scores.parquet`.")

if not froid.empty:
    st.markdown("---")
    st.subheader("4. Démarrer sans aucun incident connu")
    st.markdown(
        "Une entreprise qui n'a jamais documenté d'incident ne peut pas entraîner XGBoost. On part alors d'Isolation "
        "Forest (non supervisée), puis on bascule vers XGBoost dès que l'analyste a confirmé assez de journées "
        "malveillantes. Six règles ont été comparées en rejouant la **validation** ; la règle retenue a été "
        "appliquée une seule fois au test."
    )
    nf = {"partition": "Partition", "regle": "Règle", "bascule_vers_xgboost": "Bascule vers XGBoost",
          "auc_pr": "AUC-PR", "auc_pr_non_confirmes": "AUC-PR (non confirmés)", "inities_detectes": "Initiés détectés",
          "inities": "Initiés", "rappel_journees": "Rappel journées", "enquetes_par_jour": "Enquêtes/jour"}
    tf = froid[list(nf)].assign(bascule_vers_xgboost=froid["bascule_vers_xgboost"].map({True: "oui", False: "non"}))
    st.dataframe(fr_table(tf.rename(columns=nf), decimals=4, integers=("Initiés détectés", "Initiés")),
                 hide_index=True, use_container_width=True)
    if not tests_froid.empty:
        st.dataframe(fr_table(tests_froid.rename(columns={
            "comparaison": "Comparaison", "portee": "Portée", "ecart_auc_pr": "Écart d'AUC-PR",
            "ic_bas": "IC 95 % bas", "ic_haut": "IC 95 % haut", "p": "p"}), decimals=4),
            hide_index=True, use_container_width=True)
    render_info_box(
        "Même avec une règle choisie sur la validation, le démarrage sans incident connu reste au niveau d'Isolation "
        "Forest seule sur le test (écart non significatif). La boucle de retour ne remplace donc pas un premier "
        "jeu d'incidents étiquetés : c'est une limite de l'approche.",
        title="Constat", type_="warning",
    )
