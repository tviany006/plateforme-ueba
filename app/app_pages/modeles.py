from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st
import pandas as pd

from app.components.formatting import download_table, fr, fr_table
from app.components.navigation import render_page_header
from app.components.cards import render_info_box, render_kpi_card, render_legacy_notice
from app.components.final_results import (
    CANDIDATES,
    model_display,
    FEATURE_SET_LABELS,
    MAIN_FEATURE_SET,
    ensemble_metrics,
    ensemble_tests,
    final_extras,
    final_field,
    final_model_headline,
    final_scenarios,
    seed_stability,
)
import altair as alt

from app.theme import COLOR_ACCENT, COLOR_PRIMARY, COLOR_SUCCESS, COLOR_WARNING
from src.config import LEGACY_RESULTS_DIR, RESULTS_DIR
from src.data.loader import answers_available


# Breadcrumb

# Header
render_page_header(
    "Sélection du modèle de l'approche",
    "Quatre modèles candidats de trois paradigmes, trois jeux de variables, tests appariés : le modèle retenu est "
    "celui que choisit la validation.",
    icon="models"
)

st.markdown("---")

METRICS_PATH = LEGACY_RESULTS_DIR / "metrics_by_model.parquet"
FULL_BENCHMARK_PATH = RESULTS_DIR / "full_model_comparison.parquet"

if not answers_available():
    render_info_box(
        title="Évaluation supervisée indisponible",
        text=(
            "Les étiquettes CERT ne sont pas présentes. Les métriques "
            "ne sont donc pas affichées comme des résultats r4.2 validés."
        ),
        type_="warning",
    )
    st.stop()

headline = final_model_headline()
extras = final_extras()
ci_text = "—"
if not extras["ci"].empty:
    low, high = extras["ci"].set_index("score").loc["modèle final", "auc_pr_ic95"].split("–")
    ci_text = f"[{fr(float(low))} ; {fr(float(high))}]"

# --- 1. Modèle final -------------------------------------------------------
st.subheader("Modèle de l'approche")
st.caption(
    "Le modèle retenu est celui des quatre candidats (XGBoost, Random Forest, LSTM, Isolation Forest) qui obtient la "
    "meilleure AUC-PR de validation ; une combinaison pondérée avec les réseaux récurrents, testée sur la validation, "
    f"lui attribue tout le poids. Configurations Optuna, 5 graines, jeu principal `{MAIN_FEATURE_SET}`. "
    "Le test sert uniquement à la mesure."
)
if headline:
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("AUC-PR modèle final", f"{fr(headline['auc_pr_final'], 3)}", COLOR_SUCCESS,
                        help_text=f"IC 95 % {ci_text} · hasard {fr(headline['prevalence'], 4)}")
    with k2:
        render_kpi_card("XGBoost seul", f"{fr(headline['auc_pr_xgboost'], 3)}", COLOR_PRIMARY,
                        help_text="Moyenne des rangs sur 5 graines")
    with k3:
        render_kpi_card("LSTM seul", f"{fr(headline['auc_pr_lstm'], 3)}", COLOR_ACCENT,
                        help_text="Moyenne des rangs sur 5 graines")
    with k4:
        render_kpi_card("Initiés détectés", f"{headline['insiders_detected']} / {headline['insiders_total']}",
                        COLOR_WARNING, help_text="Au seuil de 1 % de faux positifs fixé sur la validation")
else:
    st.info("Lancez `python -m experiments.run_tuned_paired_ensemble` puis `python -m experiments.run_final_model_eval`.")

# --- 2. Quatre candidats sur trois jeux ------------------------------------
st.markdown("---")
st.subheader("Les quatre candidats sur trois jeux de variables")
show_all = st.toggle("Afficher aussi les sept autres modèles (vérification complémentaire)", value=False,
                     key="show_all_models")
feature_set = st.segmented_control(
    "Jeu de variables",
    options=list(FEATURE_SET_LABELS),
    format_func=FEATURE_SET_LABELS.get,
    default=MAIN_FEATURE_SET,
    key="comparison_feature_set",
) or MAIN_FEATURE_SET
st.caption(
    "`base` contient le volume web `n_http`, qui ne varie presque jamais chez un employé normal dans "
    "CERT r4.2 (0,44 % des journées) mais change lors des attaques (70 %) : c'est un artefact du "
    "générateur, documenté dans `results/web_volume_audit.md`. Les jeux `_robust` le retirent."
)
stability = seed_stability(feature_set)
if not stability.empty and not show_all:
    stability = stability[stability["model"].isin(CANDIDATES)]
if stability.empty:
    st.info(f"Lancez `python -m experiments.run_seed_stability --feature-set {feature_set}`.")
else:
    chart_col, table_col = st.columns([1, 1.4])
    with chart_col:
        chart_data = stability.assign(Modèle=stability["model"].map(model_display),
                                      **{"AUC-PR moyenne": stability["auc_pr_mean"]})
        st.bar_chart(chart_data, x="Modèle", y="AUC-PR moyenne", sort="-AUC-PR moyenne", horizontal=True)
    with table_col:
        st.dataframe(
            fr_table(stability.assign(model=stability["model"].map(model_display))[["model", "auc_pr_mean", "auc_pr_std", "auc_pr_min", "auc_pr_max",
                       "recall_at_fpr_0.01_mean", "f2_mean", "n_seeds"]]),
            column_config={
                "model": "Modèle",
                "auc_pr_mean": "AUC-PR moy.",
                "auc_pr_std": "Écart-type",
                "auc_pr_min": "Min",
                "auc_pr_max": "Max",
                "recall_at_fpr_0.01_mean": "Rappel à TFP 1 %",
                "f2_mean": "F2",
                "n_seeds": "Graines",
            },
            hide_index=True,
            width="stretch",
        )
    st.caption(
        "Test, moyenne sur 10 graines, configurations Optuna choisies sur la validation."
        + (" Écart-type nul : modèle déterministe à sous-échantillon d'entraînement fixé (graine 42)." if show_all else "")
    )
    download_table(stability, f"stabilite_{feature_set}")

# --- 3. Tests appariés et ensembles ----------------------------------------
st.markdown("---")
st.subheader("Tests appariés et ensembles")
metrics = ensemble_metrics()
tests = ensemble_tests()
if metrics.empty:
    st.info("Lancez `python -m experiments.run_tuned_paired_ensemble`.")
else:
    st.caption(
        "XGBoost, LSTM et GRU réglés, scores moyennés sur 5 graines (rangs centiles). Ensembles : moyenne "
        "simple des rangs, ou poids choisis sur la validation. Différences testées par bootstrap apparié "
        "sur les utilisateurs du test (2 000 tirages), puis correction de Holm-Bonferroni des comparaisons multiples."
    )
    for fs in metrics["feature_set"].unique():
        st.markdown(f"**{FEATURE_SET_LABELS.get(fs, fs)}**")
        left, right = st.columns(2)
        with left:
            st.dataframe(
                fr_table(metrics[metrics["feature_set"].eq(fs)][["score", "auc_pr", "recall_at_fpr_0.01", "weights_xgb_lstm_gru"]]),
                column_config={
                    "score": "Score",
                    "auc_pr": "AUC-PR",
                    "recall_at_fpr_0.01": "Rappel à TFP 1 %",
                    "weights_xgb_lstm_gru": "Poids (XGB, LSTM, GRU)",
                },
                hide_index=True,
                width="stretch",
            )
        with right:
            if not tests.empty:
                sub = tests[tests["feature_set"].eq(fs)].assign(
                    comparaison=lambda f: f["a"] + " − " + f["b"],
                    ic95=lambda f: f["ci_low"].map(lambda v: f"{v:+.3f}".replace(".", ",")) + " ; " + f["ci_high"].map(lambda v: f"{v:+.3f}".replace(".", ",")),
                )
                st.dataframe(
                    fr_table(sub[["comparaison", "delta_auc_pr", "ic95", "p_value",
                                  *[c for c in ("p_holm", "significant_holm") if c in sub.columns]]]),
                    column_config={
                        "comparaison": "A − B",
                        "delta_auc_pr": "Écart d'AUC-PR",
                        "ic95": "IC 95 %",
                        "p_value": "p",
                        "p_holm": "p ajustée (Holm)",
                        "significant_holm": st.column_config.CheckboxColumn("Significatif (Holm)"),
                    },
                    hide_index=True,
                    width="stretch",
                )

if not tests.empty:
    download_table(tests, "tests_apparies_ensembles")

# --- 4. Conditions terrain ---------------------------------------------------
st.markdown("---")
st.subheader("Conditions terrain et scénarios")
field = final_field()
scenarios = final_scenarios()
if field.empty:
    st.info("Lancez `python -m experiments.run_final_model_eval`.")
else:
    st.caption(
        "Seuil fixé à 1 % de faux positifs sur la validation, ou budget d'analyste de K alertes par jour "
        "(les K journées-utilisateur les mieux classées). Délai : jours entre le premier acte "
        "réel de l'initié (zone tampon comprise) et sa première alerte sur une journée malveillante ; "
        "0 = détecté le jour même, en fin de journée."
    )
    st.dataframe(
        fr_table(field),
        column_config={
            "score": "Score",
            "regle": "Règle d'alerte",
            "alertes_par_jour_moy": "Alertes / jour",
            "alertes_par_jour_max": "Max / jour",
            "precision": "Précision",
            "rappel_journees": "Rappel (journées)",
            "inities_detectes": "Initiés détectés",
            "inities_test": "Initiés au test",
            "delai_median_jours": "Délai médian (j)",
            "delai_max_jours": "Délai max (j)",
        },
        hide_index=True,
        width="stretch",
    )
    download_table(field, "conditions_terrain")
    if not scenarios.empty:
        st.markdown("**Par scénario**")
        st.dataframe(
            fr_table(scenarios),
            column_config={
                "score": "Score",
                "scenario": "Scénario",
                "journees_positives": "Journées malveillantes",
                "inities": "Initiés",
                "auc_pr": "AUC-PR",
                "rappel_tfp_1pct": "Rappel à TFP 1 %",
            },
            hide_index=True,
            width="stretch",
        )
        st.caption("Scénario 3 : 2 journées et 1 initié au test, non interprétable statistiquement.")

# --- 5. Analyses complémentaires -------------------------------------------
st.markdown("---")
st.subheader("Analyses complémentaires du modèle final")
if extras["ci"].empty:
    st.info("Lancez `python -m experiments.run_final_model_extras --feature-set ueba_robust`.")
else:
    tab_ci, tab_labels, tab_pre, tab_time = st.tabs([
        ":material/straighten: Intervalles de confiance",
        ":material/label: Combien d'initiés connus ?",
        ":material/history: Alertes avant l'attaque",
        ":material/timer: Temps de calcul",
    ])
    with tab_ci:
        st.caption("Bootstrap sur les utilisateurs du test (1 000 tirages), au seuil de 1 % de faux positifs fixé sur la validation.")
        st.dataframe(fr_table(extras["ci"]), hide_index=True, width="stretch",
                     column_config={"score": "Score", "auc_pr": "AUC-PR", "auc_pr_ic95": "IC 95 % AUC-PR",
                                    "rappel_tfp_1pct_ic95": "IC 95 % rappel", "precision_tfp_1pct_ic95": "IC 95 % précision"})
        st.markdown(
            "Les intervalles restent larges, car le test ne compte que 16 initiés : les écarts entre modèles "
            "doivent être jugés par les tests appariés (section ci-dessus), qui comparent les modèles sur les mêmes journées."
        )
    with tab_labels:
        scarcity = extras["label_scarcity"]
        summary = scarcity.groupby("inities_connus")[["auc_pr_validation", "auc_pr_test"]].mean().reset_index()
        long = summary.melt(id_vars="inities_connus", var_name="mesure", value_name="auc_pr")
        long["mesure"] = long["mesure"].map({"auc_pr_validation": "Validation", "auc_pr_test": "Test (lecture)"})
        st.altair_chart(
            alt.Chart(long).mark_line(point=True).encode(
                x=alt.X("inities_connus:Q", title="Initiés dont les attaques sont connues à l'entraînement"),
                y=alt.Y("auc_pr:Q", title="AUC-PR de XGBoost", scale=alt.Scale(domain=[0, 1])),
                color=alt.Color("mesure:N", title=None),
                tooltip=["inities_connus", "mesure", alt.Tooltip("auc_pr:Q", format=".3f")],
            ).properties(height=320),
            width="stretch",
        )
        st.markdown(
            "Tous les négatifs sont conservés ; seuls les positifs de k initiés tirés au hasard le sont (5 tirages par k). "
            "Avec 2 initiés connus, XGBoost fait moins bien que la détection non supervisée. Avec 5 (environ 56 "
            "journées malveillantes), il la dépasse en moyenne (0,263 en validation contre 0,13), mais le résultat "
            "varie beaucoup d'un tirage à l'autre. **Le gain ne devient net et régulier qu'à partir d'une dizaine "
            "d'initiés**, et la performance continue de croître jusqu'aux 36 initiés du train. En pratique, on "
            "démarre en non supervisé et l'on bascule à mesure que des incidents sont confirmés."
        )
        download_table(scarcity, "rarete_des_labels")
    with tab_pre:
        pre = extras["pre_attack"]
        st.markdown(
            f"**{int((pre['alertes_avant'] > 0).sum())} initiés sur {len(pre)}** reçoivent au moins une alerte avant "
            "leur première journée étiquetée malveillante. Trois initiés du scénario 2 sont signalés entre la moitié "
            "et les trois quarts des jours du mois qui précède ; pour eux, la première alerte tombe le premier jour du "
            "test, si bien qu'une préparation commencée pendant la zone tampon n'est pas exclue."
        )
        st.dataframe(fr_table(pre), hide_index=True, width="stretch")
        st.markdown("**Moyenne de quelques variables UEBA**")
        st.dataframe(fr_table(extras["pre_attack_features"]), hide_index=True, width="stretch")
        st.markdown(
            "Sur ces journées « avant l'attaque », les branchements USB, les copies de fichiers et l'usage du poste "
            "hors des horaires habituels sont nettement au-dessus des journées normales, et proches des journées "
            "malveillantes. Selon les étiquettes CERT, ce sont des fausses alertes, mais elles ressemblent à une phase de "
            "préparation : une piste de discussion, pas une preuve."
        )
    with tab_time:
        times = extras["timings"]
        st.dataframe(fr_table(times, decimals=2, integers=("utilisateurs_du_jour", "n_train")), hide_index=True, width="stretch",
                     column_config={"modele": "Modèle", "entrainement_s": "Entraînement (s)", "journee": "Journée scorée",
                                    "utilisateurs_du_jour": "Utilisateurs", "score_d_une_journee_ms": "Score de la journée (ms)",
                                    "n_train": "Exemples d'entraînement"})
        xgb = times[times["modele"].eq("xgboost")].iloc[0]
        st.markdown(
            f"Le modèle retenu, XGBoost, moyenne 5 graines : environ **{fr(xgb['entrainement_s'] * 5, 0)} secondes** "
            f"d'entraînement sur un processeur et **{fr(xgb['score_d_une_journee_ms'] * 5, 0)} ms** pour scorer une "
            "journée complète, ce qui permet un réentraînement régulier et un score quotidien sans infrastructure "
            "particulière. Le LSTM et le GRU, plus lents, ne sont pas retenus."
        )
        cout = RESULTS_DIR / "cout_operationnel.json"
        if cout.exists():
            import json

            c = json.loads(cout.read_text(encoding="utf-8"))
            st.markdown("**En service, sur une journée réelle** (portable sans processeur graphique)")
            cols = st.columns(3)
            cols[0].metric("Noter les journées et la file d'alertes", f"{c['alertes_ms']} ms",
                           help=f"{c['employes_actifs']} employés actifs le {pd.Timestamp(c['jour']):%d/%m/%Y}, "
                                f"journée la plus chargée du test ; {c['alertes']} alertes.")
            cols[1].metric("Expliquer les alertes", f"{c['explication_ms']} ms")
            cols[2].metric("Classer les employés à examiner", f"{c['employes_ms']} ms",
                           help=f"Fenêtre de trois semaines, {c['journees_fenetre']} journées.")
            st.caption(f"Outil enregistré : {fr(c['taille_mo'], 1)} Mo (cinq modèles XGBoost). Le calcul nocturne des "
                       "variables n'est pas inclus. Source : `results/cout_operationnel.json`.")

# --- 5. Benchmark de référence et historique --------------------------------
st.markdown("---")
with st.expander("Comparaison de référence (paramètres par défaut, une graine)"):
    if FULL_BENCHMARK_PATH.exists():
        expanded = pd.read_parquet(FULL_BENCHMARK_PATH)
        st.caption(
            "Première comparaison des 11 modèles sur `base`, avant Optuna, avec une seule graine. "
            "Conservé pour la traçabilité ; les résultats ci-dessus le remplacent."
        )
        st.dataframe(
            fr_table(expanded.sort_values("auc_pr", ascending=False)[
                ["model", "paradigm", "auc_pr", "auc_roc", "precision", "recall", "f2",
                 "false_positive_rate", "precision_at_10", "train_seconds"]
            ], decimals=4),
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("Lancez `python -m experiments.run_full_model_comparison`.")

with st.expander("Version antérieure de l'étude (3 modèles, ancien protocole)"):
    render_legacy_notice("Ce tableau")
    if METRICS_PATH.exists():
        st.dataframe(fr_table(pd.read_parquet(METRICS_PATH)), width="stretch")
    else:
        st.info("Résultats historiques absents.")
