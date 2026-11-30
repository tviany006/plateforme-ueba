"""Validation glissante (walk-forward) du modèle final."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import altair as alt
import pandas as pd
import streamlit as st

from app.components.cards import render_info_box, render_kpi_card
from app.components.final_results import FEATURE_SET_LABELS, MAIN_FEATURE_SET, final_walk_forward
from app.components.formatting import download_figure, download_table, fr, fr_table, pluriel
from app.components.navigation import render_page_header
from app.theme import COLOR_ACCENT, COLOR_PRIMARY, COLOR_SUCCESS, COLOR_WARNING

render_page_header(
    "Robustesse temporelle (walk-forward)",
    "Le modèle de l'approche reste-t-il performant quand on le réentraîne et l'évalue sur des périodes successives ? "
    "XGBoost, le LSTM, le GRU et leur combinaison pondérée sont réentraînés à chaque pli.",
    icon="trend",
)

folds = final_walk_forward()
if folds.empty:
    st.warning("Aucun résultat trouvé. Lancez `python -m experiments.run_final_walk_forward --feature-set ueba_robust`.")
    st.stop()

SCORE_LABELS = {"modèle final": "Combinaison pondérée (poids choisis par pli)", "xgboost": "XGBoost", "lstm": "LSTM",
                "gru": "GRU"}
folds = folds.assign(modele=folds["score"].map(SCORE_LABELS).fillna(folds["score"]))
# Un pli dont le test compte moins de 10 journées malveillantes ou un seul initié
# n'est pas interprétable : il est affiché mais exclu des indicateurs.
readable = folds[folds["n_test_positive"].ge(10) & folds["n_test_insiders"].ge(2)]
excluded = sorted(set(folds["fold"]) - set(readable["fold"]))
summary = readable.groupby("score")["auc_pr"].agg(["mean", "std"])
best_per_fold = readable.loc[readable.groupby("fold")["auc_pr"].idxmax(), "score"]

with st.container(border=True):
    st.caption(
        f"Jeu {FEATURE_SET_LABELS[MAIN_FEATURE_SET]} · {readable['fold'].nunique()} plis interprétables sur "
        f"{folds['fold'].nunique()}"
        + (f" (pli {', '.join(map(str, excluded))} exclu des indicateurs : trop peu de positifs ou un seul initié)"
           if excluded else "")
    )
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("AUC-PR moyenne · combinaison",
                        f"{fr(summary.loc['modèle final', 'mean'], 3)}", COLOR_SUCCESS,
                        help_text=f"± {fr(summary.loc['modèle final', 'std'], 3)} sur les plis")
    with k2:
        render_kpi_card("AUC-PR moyenne · XGBoost", f"{fr(summary.loc['xgboost', 'mean'], 3)}", COLOR_PRIMARY,
                        help_text=f"± {fr(summary.loc['xgboost', 'std'], 3)}")
    with k3:
        render_kpi_card("AUC-PR moyenne · LSTM", f"{fr(summary.loc['lstm', 'mean'], 3)}", COLOR_ACCENT,
                        help_text=f"± {fr(summary.loc['lstm', 'std'], 3)}")
    with k4:
        render_kpi_card("Plis gagnés par la combinaison",
                        f"{int((best_per_fold == 'modèle final').sum())} / {readable['fold'].nunique()}",
                        COLOR_WARNING, help_text="Meilleure AUC-PR du pli")

render_info_box(
    title="Protocole",
    text=(
        "Pour chaque pli, le train couvre tout le passé disponible ; la validation (12 % des dates) puis "
        "le test (12 % suivants) viennent ensuite, avec la même zone tampon de 14 jours et le même "
        "rattachement des incidents que le découpage principal. Les configurations Optuna ne sont pas "
        "re-réglées par pli. Les plis 2 à 5 recouvrent la période de validation ou de test du découpage "
        "principal : c'est une analyse de robustesse temporelle, pas une estimation indépendante."
    ),
    type_="info",
)

st.subheader("Plis successifs")
bounds = folds.drop_duplicates("fold")[["fold", "train_end", "test_start", "test_end"]].copy()
for column in ("train_end", "test_start", "test_end"):
    bounds[column] = pd.to_datetime(bounds[column])
start = pd.Timestamp("2010-01-02")
segments = pd.concat([
    bounds.assign(debut=start, fin=bounds["train_end"], periode="Entraînement"),
    bounds.assign(debut=bounds["train_end"] + pd.Timedelta(days=14),
                  fin=bounds["test_start"] - pd.Timedelta(days=14), periode="Validation"),
    bounds.assign(debut=bounds["test_start"], fin=bounds["test_end"], periode="Test"),
], ignore_index=True)
st.altair_chart(
    alt.Chart(segments).mark_bar(height=18).encode(
        x=alt.X("debut:T", title=None, axis=alt.Axis(format="%m/%Y")), x2="fin:T",
        y=alt.Y("fold:O", title="Pli"),
        color=alt.Color("periode:N", title=None, scale=alt.Scale(domain=["Entraînement", "Validation", "Test"],
                                                                range=["#2a78d6", "#e9a23b", "#1E8449"])),
        tooltip=["fold", "periode", alt.Tooltip("debut:T", format="%d/%m/%Y"), alt.Tooltip("fin:T", format="%d/%m/%Y")],
    ).properties(height=200),
    width="stretch",
)
st.caption("Le train grandit d'un pli à l'autre ; entre chaque période, une zone tampon de 14 jours (approximation visuelle).")
download_figure(Path(__file__).resolve().parents[2] / "memoire" / "figures" / "pres_walk_forward.png")

tab_curves, tab_folds = st.tabs([":material/show_chart: Performance par pli", ":material/calendar_month: Détail des plis"])

with tab_curves:
    metric = st.segmented_control(
        "Métrique",
        options=["auc_pr", "recall_at_fpr_0.01"],
        format_func={"auc_pr": "AUC-PR", "recall_at_fpr_0.01": "Rappel à 1 % de faux positifs"}.get,
        default="auc_pr",
        required=True,
        key="wf_metric",
    )
    chart = (
        # Colonne sans point : Vega lit « recall_at_fpr_0.01 » comme un champ imbriqué.
        alt.Chart(folds.assign(valeur=folds[metric]))
        .mark_line(point=True)
        .encode(
            x=alt.X("fold:O", title="Pli"),
            y=alt.Y("valeur:Q", title=None, scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("modele:N", title="Score"),
            tooltip=["fold", "modele", alt.Tooltip("valeur:Q", format=".3f"),
                     "n_train_positive", "n_test_positive", "n_test_insiders"],
        )
    )
    st.altair_chart(chart, width="stretch")
    train_pos = folds.drop_duplicates("fold").set_index("fold")["n_train_positive"]
    note = (
        "La performance croît avec le nombre de journées malveillantes vues à l'entraînement "
        f"({train_pos.iloc[0]} au pli {train_pos.index[0]}, {train_pos.loc[readable['fold'].max()]} au pli "
        f"{readable['fold'].max()}). Dans chaque pli, les poids de la combinaison XGBoost / LSTM / GRU sont choisis sur la validation "
        "du pli."
    )
    for fold in excluded:
        row = folds[folds["fold"].eq(fold)].iloc[0]
        note += (f" Le pli {fold} ne contient que {row['n_test_positive']} journées malveillantes et "
                 f"{pluriel(int(row['n_test_insiders']), 'initié')} au test : il n'est pas interprétable.")
    st.caption(note)

with tab_folds:
    st.dataframe(
        fr_table(folds[["fold", "train_end", "test_start", "test_end", "n_train_positive", "n_test_positive",
               "n_test_insiders", "modele", "auc_pr", "recall_at_fpr_0.01", "test_fpr_at_fpr_0.01"]]),
        column_config={
            "fold": "Pli",
            "train_end": "Fin du train",
            "test_start": "Début du test",
            "test_end": "Fin du test",
            "n_train_positive": "Positifs (train)",
            "n_test_positive": "Positifs (test)",
            "n_test_insiders": "Initiés (test)",
            "modele": "Score",
            "auc_pr": "AUC-PR",
            "recall_at_fpr_0.01": "Rappel à TFP 1 %",
            "test_fpr_at_fpr_0.01": "TFP réel au test",
        },
        hide_index=True,
        width="stretch",
    )
    download_table(folds, "walk_forward_modele_final")
    st.caption("Source : `results/final_walk_forward_ueba_robust.md`, généré par `experiments/run_final_walk_forward.py`.")
