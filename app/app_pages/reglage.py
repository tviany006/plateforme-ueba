"""Réglage des hyperparamètres (Optuna), ablation des variables UEBA et courbes d'apprentissage."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import altair as alt
import pandas as pd
import streamlit as st

from app.components.final_results import (
    FEATURE_SET_LABELS,
    MAIN_FEATURE_SET,
    benchmark,
    hyperparam_search,
    learning_curves,
    model_display,
    paired_tests_default,
)
from app.components.formatting import download_figure, download_table, fr, fr_table
from app.components.navigation import render_page_header
from src.config import RESULTS_DIR

FIGURES = Path(__file__).resolve().parents[2] / "memoire" / "figures"

render_page_header(
    "Réglage et ablation",
    "Comment les hyperparamètres, les familles de variables UEBA et la quantité de données influencent les modèles.",
    icon="features",
)

tab_optuna, tab_ablation, tab_curves, tab_window = st.tabs([
    ":material/tune: Optuna",
    ":material/stacks: Ablation UEBA",
    ":material/show_chart: Courbes d'apprentissage",
    ":material/view_week: Fenêtre séquentielle",
])

with tab_optuna:
    feature_set = st.segmented_control(
        "Jeu de variables", options=list(FEATURE_SET_LABELS), format_func=FEATURE_SET_LABELS.get,
        default=MAIN_FEATURE_SET, required=True, key="optuna_set",
    )
    search = hyperparam_search(feature_set)
    if search.empty:
        st.info(f"Lancez `python -m experiments.run_hyperparam_search --feature-set {feature_set}`.")
    else:
        st.caption(
            "Optuna (échantillonneur TPE, graine 42), objectif : AUC-PR de la **validation**. Le premier essai est "
            "la configuration par défaut ; le test n'est jamais lu. Budget fixé à l'avance : "
            "12 à 40 essais par modèle."
        )
        search = search.assign(model=search["model"].map(model_display)).rename(columns={"defaut": "Défaut", "optuna": "Optuna"})
        melted = search.melt(id_vars="model", value_vars=["Défaut", "Optuna"], var_name="configuration",
                             value_name="auc_pr")
        st.altair_chart(
            alt.Chart(melted).mark_bar().encode(
                x=alt.X("auc_pr:Q", title="AUC-PR de validation"),
                y=alt.Y("model:N", sort="-x", title=None),
                yOffset="configuration:N",
                color=alt.Color("configuration:N", title=None,
                                scale=alt.Scale(domain=["Défaut", "Optuna"], range=["#B8C2D1", "#2a78d6"])),
                tooltip=["model", "configuration", alt.Tooltip("auc_pr:Q", format=".3f")],
            ),
            width="stretch",
        )
        st.dataframe(fr_table(search, integers=("essais",)), hide_index=True, width="stretch")
        download_table(search, f"optuna_{feature_set}")

with tab_ablation:
    st.caption(
        "Comparaison des 11 modèles avec les paramètres par défaut et une graine : chaque jeu ajoute une famille "
        "de variables UEBA au précédent. `ueba_robust` retire ensuite les variables de volume web."
    )
    ablation_sets = {
        "base": "12 variables de base",
        "ueba_profile": "+ écart au profil personnel et horaires (41)",
        "ueba_peers": "+ groupes de pairs LDAP (53)",
        "ueba_full": "+ contenu web, courriel, fichiers (67)",
        "ueba_robust": "ueba_full sans volume web (63)",
    }
    rows = []
    for fs, label in ablation_sets.items():
        frame = benchmark(fs)
        if not frame.empty:
            rows.append(frame[["model", "auc_pr"]].assign(model=frame["model"].map(model_display), jeu=fs,
                                                          description=label))
    if rows:
        ablation = pd.concat(rows, ignore_index=True)
        models = st.multiselect(
            "Modèles", sorted(ablation["model"].unique()),
            default=["XGBoost", "Random Forest", "LSTM", "Isolation Forest"], key="ablation_models",
        )
        shown = ablation[ablation["model"].isin(models)]
        st.altair_chart(
            alt.Chart(shown).mark_line(point=True).encode(
                x=alt.X("jeu:N", sort=list(ablation_sets), title=None),
                y=alt.Y("auc_pr:Q", title="AUC-PR (test)"),
                color=alt.Color("model:N", title="Modèle"),
                tooltip=["model", "jeu", "description", alt.Tooltip("auc_pr:Q", format=".3f")],
            ),
            width="stretch",
        )
        pivot = ablation.pivot(index="model", columns="jeu", values="auc_pr")[list(ablation_sets)].reset_index()
        st.dataframe(fr_table(pivot.sort_values("ueba_robust", ascending=False)), hide_index=True, width="stretch")
        download_table(pivot, "ablation_ueba")
    tests = paired_tests_default()
    if not tests.empty:
        hs2 = tests[tests["hypothesis"].str.startswith("HS1") | tests["hypothesis"].str.startswith("Robustesse")]
        st.markdown("**Tests appariés (bootstrap sur les utilisateurs du test)**")
        st.dataframe(
            fr_table(hs2[["hypothesis", "a", "b", "delta_auc_pr", "ci_low", "ci_high", "p_value",
                          *[c for c in ("p_holm", "significant_holm") if c in hs2.columns]]]),
            hide_index=True, width="stretch",
        )
    st.markdown(
        "**Lecture.** L'écart au profil personnel apporte le gain le plus fort ; l'apport des groupes de pairs et du "
        "contenu n'est pas significatif après correction de Holm. Le passage de `ueba_full` à `ueba_robust` mesure la part de l'artefact "
        "du volume web. Ces jeux contiennent le volume web : l'ablation est refaite sans lui ci-dessous."
    )
    robust_path = RESULTS_DIR / "ablation_robuste.parquet"
    if robust_path.exists():
        st.markdown("**Ablation sans volume web** (XGBoost, paramètres par défaut, scores moyennés sur 5 graines)")
        robust = pd.read_parquet(robust_path)
        st.dataframe(
            fr_table(robust[["famille", "variables", "auc_pr_validation", "auc_pr_test"]].rename(columns={
                "famille": "Jeu (cumulatif)", "variables": "Variables",
                "auc_pr_validation": "AUC-PR validation", "auc_pr_test": "AUC-PR test"}),
                integers=("Variables",)),
            hide_index=True, width="stretch",
        )
        st.caption(
            "Le profil personnel et les horaires apportent l'essentiel ; les pairs rien de mesurable ; le contenu "
            "+0,083, presque entièrement dû aux variables de sites d'emploi et de divulgation, qui reprennent les "
            "scénarios CERT (`results/ablation_robuste.md`, page Hypothèses pour les tests)."
        )

with tab_curves:
    curve_set = st.segmented_control(
        "Jeu de variables", options=["base", "base_robust"], format_func=FEATURE_SET_LABELS.get,
        default="base_robust", required=True, key="curve_set",
    )
    curves = learning_curves(curve_set)
    if curves.empty:
        st.info(f"Lancez `python -m experiments.run_learning_curves --feature-set {curve_set}`.")
    else:
        st.caption(
            "AUC-PR selon la taille du train (sous-échantillon stratifié, 3 graines), sur l'entraînement et sur la "
            "validation ; le test n'est pas lu."
        )
        curves = curves.assign(model=curves["model"].map(model_display))
        summary = (curves.groupby(["model", "train_size"])[["train_auc_pr", "validation_auc_pr"]].mean()
                   .reset_index().melt(id_vars=["model", "train_size"], var_name="mesure", value_name="auc_pr"))
        summary["mesure"] = summary["mesure"].map({"train_auc_pr": "Entraînement", "validation_auc_pr": "Validation"})
        st.altair_chart(
            alt.Chart(summary).mark_line(point=True).encode(
                x=alt.X("train_size:Q", scale=alt.Scale(type="log"), title="Taille du train (journées)"),
                y=alt.Y("auc_pr:Q", title="AUC-PR"),
                color=alt.Color("mesure:N", title=None),
                strokeDash="mesure:N",
                facet=alt.Facet("model:N", columns=5, title=None),
                tooltip=["model", "train_size", "mesure", alt.Tooltip("auc_pr:Q", format=".3f")],
            ).properties(width=170, height=170),
        )
        st.markdown(
            "**Lecture.** XGBoost progresse jusqu'au train complet, sans plateau. Pour MLP, LSTM, GRU et "
            "l'autoencodeur, l'AUC-PR d'entraînement reste au niveau de la validation : c'est un "
            "**sous-apprentissage** (capacité ou représentation insuffisantes), pas un manque de données."
        )
        download_figure(FIGURES / f"learning_curves_{curve_set}.png")

with tab_window:
    st.caption(
        "LSTM et GRU consomment une fenêtre de jours consécutifs. Trois tailles ont été comparées sur la "
        f"**validation** (meilleure AUC-PR après Optuna, jeu `{MAIN_FEATURE_SET}`)."
    )
    rows = []
    for size, tag in ((5, f"{MAIN_FEATURE_SET}_w5"), (10, MAIN_FEATURE_SET), (20, f"{MAIN_FEATURE_SET}_w20")):
        search = hyperparam_search(tag)
        for model in ("lstm", "gru"):
            if not search.empty and model in set(search["model"]):
                rows.append({"fenêtre (jours)": size, "modèle": model_display(model),
                             "AUC-PR validation": float(search.set_index("model").loc[model, "optuna"])})
    if rows:
        window = pd.DataFrame(rows)
        st.dataframe(fr_table(window.pivot(index="fenêtre (jours)", columns="modèle", values="AUC-PR validation").reset_index()),
                     hide_index=True, width="stretch")
        from src.config import RESULTS_DIR

        finals = {}
        for size, name in ((10, "tuned_paired_ensemble_metrics.parquet"), (20, "tuned_paired_ensemble_metrics_w20.parquet")):
            path = RESULTS_DIR / name
            if path.exists():
                frame = pd.read_parquet(path)
                row = frame[frame["feature_set"].eq(MAIN_FEATURE_SET) & frame["score"].eq("ensemble pondéré")]
                if not row.empty:
                    finals[size] = float(row["validation_auc_pr"].iloc[0])
        if len(finals) == 2:
            st.markdown(
                "**Fenêtre.** Combinaison pondérée XGBoost / LSTM / GRU (poids choisis sur la validation) : AUC-PR de validation "
                f"{fr(finals[20])} avec 20 jours contre {fr(finals[10])} avec 10 jours. La fenêtre de 10 jours "
                "est celle du protocole ; 20 jours est rapporté comme analyse de sensibilité."
            )
    else:
        st.info("Lancez `python -m experiments.run_hyperparam_search --feature-set ueba_robust --window-size 20`.")
