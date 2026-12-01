"""Verdict chiffré des hypothèses du mémoire, version 2 (option A) : HP, HS1, HS2, HS3.

Sujet : « Proposition d'une analyse comportementale pour la détection des menaces
internes ». HP porte sur l'approche à deux niveaux, HS1 sur les indicateurs, HS2 sur
le risque par employé et HS3 sur la boucle de retour de l'analyste ; le choix du
modèle (QS2) se fait entre quatre candidats. Les badges et les chiffres principaux
sont calculés à partir de `results/`.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import streamlit as st

from app.components.final_results import (
    CANDIDATES,
    FEATURE_SET_LABELS,
    MAIN_FEATURE_SET,
    analyst_loop,
    employee_level,
    ensemble_tests,
    final_extras,
    final_model_composition,
    final_model_headline,
    final_tradeoff,
    paired_tests_default,
    model_display,
    random_forest_full,
    seed_stability,
)
from app.components.formatting import download_table, fr, fr_table
from app.components.navigation import render_page_header
from src.config import RESULTS_DIR

render_page_header(
    "Hypothèses de recherche",
    "Ce que disent les résultats sur chaque hypothèse de l'approche proposée, avec les preuves chiffrées.",
    icon="models",
)

stability = {fs: seed_stability(fs) for fs in FEATURE_SET_LABELS}
if any(frame.empty for frame in stability.values()):
    st.warning("Résultats de stabilité incomplets. Lancez `python -m experiments.run_seed_stability` sur les trois jeux.")
    st.stop()
tests = ensemble_tests()
default_tests = paired_tests_default()
headline = final_model_headline()
extras = final_extras()
employee = employee_level()
loop = analyst_loop()
BUDGET = 5


def mean(fs: str, model: str, metric: str = "auc_pr_mean") -> float:
    table = stability[fs].set_index("model")
    return float(table.loc[model, metric]) if model in table.index else float("nan")


def tuned(fs: str, a: str, b: str) -> pd.Series | None:
    if tests.empty:
        return None
    row = tests[tests["feature_set"].eq(fs) & tests["a"].eq(a) & tests["b"].eq(b)]
    return None if row.empty else row.iloc[0]


def default_test(a: str, b: str) -> pd.Series | None:
    if default_tests.empty:
        return None
    row = default_tests[default_tests["a"].eq(a) & default_tests["b"].eq(b)]
    return None if row.empty else row.iloc[0]


ABLATION_PATH = RESULTS_DIR / "ablation_robuste_tests.parquet"
ablation_tests = pd.read_parquet(ABLATION_PATH) if ABLATION_PATH.exists() else pd.DataFrame()
if not ablation_tests.empty:
    ablation_tests = ablation_tests.assign(
        significant_5pct=(ablation_tests["ci_low"] > 0) | (ablation_tests["ci_high"] < 0))


def ablation_test(a: str, b: str) -> pd.Series | None:
    """Apport d'une famille UEBA sans volume web (`results/ablation_robuste.md`)."""
    if ablation_tests.empty:
        return None
    row = ablation_tests[ablation_tests["a"].eq(a) & ablation_tests["b"].eq(b)]
    return None if row.empty else row.iloc[0]


def holm_verdict(row) -> str:
    """Verdict après correction de Holm-Bonferroni (repli sur l'IC 95 % si absente)."""
    holm = row["significant_holm"] if "significant_holm" in row else row["significant_5pct"]
    if holm:
        return f"significatif après correction de Holm (p ajustée {fr(row['p_holm'])})" if "p_holm" in row else "significatif"
    if row["significant_5pct"]:
        return f"significatif sans correction, **mais non significatif après correction de Holm** (p ajustée {fr(row['p_holm'])})"
    return "non significatif"


def test_line(row: pd.Series | None, label: str) -> str:
    if row is None:
        return f"- {label} : test absent"
    return (f"- {label} : écart {fr(row['delta_auc_pr'])} [IC 95 % {fr(row['ci_low'])} ; "
            f"{fr(row['ci_high'])}], {holm_verdict(row)}")


def significant_gain(row: pd.Series | None) -> bool:
    if row is None:
        return False
    holm = row["significant_holm"] if "significant_holm" in row else row["significant_5pct"]
    return bool(holm) and row["delta_auc_pr"] > 0


def ci_low(text: str) -> float:
    """Borne basse d'un intervalle écrit « 0.638–0.901 »."""
    return float(str(text).replace("–", "-").split("-")[0])


st.info(
    "**L'approche proposée**, en deux niveaux : un score journalier, donné par un modèle choisi sur la validation "
    "parmi quatre candidats (XGBoost, Random Forest, LSTM, Isolation Forest), puis un **risque par employé**, "
    "maximum des scores de ses cinq dernières journées actives. Une **boucle** réentraîne le modèle chaque semaine "
    "avec les décisions de l'analyste. Les règles de verdict ont été fixées avant les calculs. Lecture des tests : "
    "deux scores sont comparés sur les mêmes journées par bootstrap apparié sur les utilisateurs.",
    icon=":material/info:",
)

# --- HP ---------------------------------------------------------------------
with st.container(border=True):
    st.markdown("### HP — L'approche à deux niveaux détecte les menaces internes de façon fiable et exploitable")
    ci = extras["ci"]
    final_ci = ci[ci["score"].eq("modèle final")] if not ci.empty else ci
    if headline and not final_ci.empty:
        low = ci_low(final_ci.iloc[0]["auc_pr_ic95"])
        lift = headline["auc_pr_final"] / headline["prevalence"]
        all_found = headline["insiders_detected"] == headline["insiders_total"]
        hp_ok = low > 10 * headline["prevalence"] and all_found
        st.markdown(":green-badge[Confirmée] :orange-badge[Avec réserves]" if hp_ok else ":orange-badge[Partielle]")
        st.markdown(
            "Règle : *borne basse de l'IC 95 % de l'AUC-PR au moins dix fois la prévalence, et majorité des initiés "
            "signalés.*"
        )
        lines = [
            f"- Modèle de l'approche : **{final_model_composition()}**, choisi sur la validation parmi quatre candidats.",
            f"- AUC-PR du test : **{fr(headline['auc_pr_final'])}** [IC 95 % "
            f"{str(final_ci.iloc[0]['auc_pr_ic95']).replace('.', ',').replace('–', ' ; ')}], soit environ "
            f"{lift:.0f} fois le hasard (prévalence {fr(headline['prevalence'], 4)}) ; seuil de la règle : "
            f"{fr(10 * headline['prevalence'], 3)}.",
            f"- Initiés du test détectés au niveau journée : **{headline['insiders_detected']} sur "
            f"{headline['insiders_total']}** au seuil de 1 % de faux positifs (rappel des journées {fr(headline['recall'])}).",
        ]
        if not employee.empty:
            emp = employee[employee["partition"].eq("test") & employee["niveau"].eq("employé") & employee["budget"].eq(BUDGET)]
            if not emp.empty:
                lines.append(f"- Au niveau employé (file de {BUDGET} par jour) : **{int(emp.iloc[0]['inities_detectes'])} "
                             f"sur {int(emp.iloc[0]['inities'])}** initiés détectés.")
        st.markdown("\n".join(lines))
        tradeoff = final_tradeoff()
        if not tradeoff.empty:
            shown = tradeoff[tradeoff["tfp_vise"].isin([0.001, 0.005, 0.01, 0.05])].assign(
                tfp_vise=lambda f: (f["tfp_vise"] * 100).map(lambda v: f"{fr(v, 1)} %"))
            st.caption("Exploitabilité au niveau journée : compromis alertes / détection sur le test, seuils fixés sur la validation.")
            st.dataframe(
                fr_table(shown[["tfp_vise", "alertes_par_jour", "precision", "rappel", "inities_detectes", "inities_test"]]
                         .rename(columns={"tfp_vise": "TFP visé", "alertes_par_jour": "Alertes par jour",
                                          "precision": "Précision", "rappel": "Rappel des journées",
                                          "inities_detectes": "Initiés détectés", "inities_test": "Initiés du test"})),
                hide_index=True, width="stretch",
            )
        st.markdown(
            "**Lecture.** La borne basse de l'intervalle de confiance reste très au-dessus du seuil fixé, et aucun "
            "initié du test n'échappe à l'approche. **Réserves** : données synthétiques (CERT r4.2), "
            f"{headline['insiders_total']} initiés seulement au test, forte variabilité d'une période à l'autre "
            "(validation glissante), et deux variables de contenu reprennent des domaines cités par les scénarios."
        )
    else:
        st.warning("Résultats du modèle final absents. Lancez `python -m experiments.run_final_model_eval`.")

# --- HS1 --------------------------------------------------------------------
with st.container(border=True):
    st.markdown("### HS1 — Les indicateurs comportementaux distinguent mieux que les compteurs d'activité bruts")
    gain = default_test("xgboost (ueba_robust)", "xgboost (base_robust)")
    st.markdown(":green-badge[Confirmée] :orange-badge[Avec réserves]" if significant_gain(gain)
                else ":gray-badge[Non démontrée]")
    st.markdown("Règle : *gain d'AUC-PR significatif après correction de Holm, sur des jeux sans volume web.*")
    rows = [
        {"Modèle": name, "Compteurs bruts (base_robust)": mean("base_robust", model),
         "Indicateurs UEBA (ueba_robust)": mean("ueba_robust", model)}
        for model, name in CANDIDATES.items()
    ]
    st.caption("AUC-PR moyenne du test sur 10 graines, sans les variables de volume web (artefact du générateur).")
    st.dataframe(fr_table(pd.DataFrame(rows)), hide_index=True, width="stretch")
    st.markdown("\n".join([
        "Tests appariés :",
        test_line(gain, "XGBoost, indicateurs UEBA − compteurs bruts"),
        "",
        "Apport de chaque famille, sans volume web (XGBoost, paramètres par défaut, 5 graines) :",
        test_line(ablation_test("ueba_profile_robust", "base_robust"), "profil personnel et horaires"),
        test_line(ablation_test("ueba_peers_robust", "ueba_profile_robust"), "groupes de pairs"),
        test_line(ablation_test("ueba_robust", "ueba_peers_robust"), "contenu (web, courriel, fichiers)"),
    ]))
    st.markdown(
        f"**Lecture.** Les indicateurs comportementaux font passer XGBoost de {fr(mean('base_robust', 'xgboost'))} "
        f"à {fr(mean('ueba_robust', 'xgboost'))} d'AUC-PR, et les modèles supervisés en profitent tous. L'écart au "
        "**profil personnel** porte l'essentiel du gain ; les groupes de pairs n'apportent rien de mesurable. "
        "**Réserve** : l'apport du contenu correspond presque entièrement à quatre variables (sites d'emploi et de "
        "divulgation, et leurs écarts au profil) qui reprennent des domaines cités par les scénarios CERT ; les "
        "retirer coûte 0,081 d'AUC-PR."
    )

# --- QS2 : choix du modèle --------------------------------------------------
with st.container(border=True):
    st.markdown("### QS2 — Le choix du modèle parmi quatre candidats")
    st.markdown(
        "Question de recherche, sans hypothèse associée : *parmi quatre modèles de trois paradigmes, lequel "
        "transforme les écarts en un score journalier fiable ?* Règle : la meilleure AUC-PR de **validation**."
    )
    rows = [{"Jeu": fs, **{name: mean(fs, model) for model, name in CANDIDATES.items()}} for fs in FEATURE_SET_LABELS]
    st.caption("AUC-PR moyenne du test sur 10 graines (configurations Optuna).")
    st.dataframe(fr_table(pd.DataFrame(rows)), hide_index=True, width="stretch")
    st.markdown("\n".join([
        "Tests appariés :",
        test_line(default_test("xgboost (base)", "random_forest (base)"), "`base` (paramètres par défaut), XGBoost − Random Forest"),
        test_line(tuned("ueba_robust", "xgboost", "lstm"), "`ueba_robust`, XGBoost − LSTM (moyennés sur 5 graines)"),
        test_line(tuned(MAIN_FEATURE_SET, "xgboost + lstm", "xgboost"), "`ueba_robust`, XGBoost + LSTM − XGBoost (a posteriori)"),
    ]))
    st.markdown(
        f"**Lecture.** XGBoost obtient la meilleure AUC-PR de test et varie très peu d'une graine à l'autre "
        f"(écart-type {fr(mean('ueba_robust', 'xgboost', 'auc_pr_std'))}). Le LSTM est instable "
        f"(± {fr(mean('ueba_robust', 'lstm', 'auc_pr_std'))}) et Isolation Forest, sans étiquette, reste au voisinage "
        "du hasard ; il garde un rôle de point de départ quand aucun incident n'est connu."
    )
    rf_full, xgb_seeds = random_forest_full()
    if not rf_full["seeds"].empty and not xgb_seeds.empty:
        summary = rf_full["seeds"].groupby("modele")[["auc_pr_validation", "auc_pr_test"]].mean()
        summary.index = summary.index.map(model_display)
        summary.loc["XGBoost (190 289 journées)"] = xgb_seeds[["auc_pr_validation", "auc_pr_test"]].mean()
        st.markdown("**Analyse de sensibilité : Random Forest sur toutes les journées.** Dans la comparaison des candidats, Random "
                    "Forest est entraîné sur 50 000 journées, XGBoost sur 190 289. À données égales :")
        st.dataframe(fr_table(summary.reset_index().rename(columns={
            "modele": "Modèle", "auc_pr_validation": "AUC-PR validation (10 graines)", "auc_pr_test": "AUC-PR test (10 graines)"})),
            hide_index=True, width="stretch")
        st.markdown("\n".join(test_line(row, f"{model_display(row['a'])} − {model_display(row['b'])}, scores moyennés sur 5 graines")
                              for _, row in rf_full["tests"].iterrows()))
        st.markdown(
            "**Lecture.** À données égales, les deux ensembles d'arbres sont au coude-à-coude : Random Forest est "
            "légèrement devant en validation, XGBoost devant au test, sans écart significatif. L'écart de la comparaison "
            "tenait surtout au sous-échantillon. La règle, appliquée avant toute lecture du test aux configurations du "
            "candidats, a désigné XGBoost ; ce choix est conservé et sa sensibilité aux conditions d'entraînement "
            "est déclarée comme une limite (`results/random_forest_complet.md`)."
        )

# --- HS2 --------------------------------------------------------------------
with st.container(border=True):
    st.markdown("### HS2 — Le risque par employé réduit la charge de l'analyste sans retarder la détection")
    st.markdown(
        "Règle : *à budget égal, autant d'initiés détectés qu'au niveau journée, moins de nouvelles enquêtes par jour "
        "et un délai médian inférieur ou égal.*"
    )
    if employee.empty:
        st.warning("Résultats absents. Lancez `python -m experiments.run_risque_employe`.")
    else:
        test = employee[employee["partition"].eq("test")]
        verdicts = []
        for budget, rows_b in test.groupby("budget"):
            level = rows_b.set_index("niveau")
            day, emp = level.loc["journée"], level.loc["employé"]
            verdicts.append((budget, emp["inities_detectes"] >= day["inities_detectes"]
                             and emp["enquetes_par_jour"] < day["enquetes_par_jour"]
                             and emp["delai_median_jours"] <= day["delai_median_jours"]))
        ok_main = dict(verdicts).get(BUDGET, False)
        all_ok = all(v for _, v in verdicts)
        st.markdown(":orange-badge[Partiellement confirmée]" if ok_main and not all_ok
                    else ":green-badge[Confirmée]" if all_ok else ":orange-badge[Non confirmée]")
        names = {"niveau": "Niveau", "budget": "Budget", "enquetes_par_jour": "Enquêtes / jour",
                 "employes_distincts": "Employés à examiner", "inities_detectes": "Initiés détectés",
                 "delai_median_jours": "Délai médian (j)", "rappel_journees": "Rappel journées"}
        st.dataframe(fr_table(test[list(names)].rename(columns=names), integers=("Budget", "Employés à examiner", "Initiés détectés")),
                     hide_index=True, width="stretch")
        failing = [str(b) for b, v in verdicts if not v]
        st.markdown(
            f"**Lecture.** Au budget de {BUDGET} employés par jour, le niveau employé détecte autant d'initiés, avec le "
            "même délai médian, en ouvrant environ un tiers d'enquêtes en moins ; même gain au budget de 10. "
            + (f"**Réserves** : la règle n'est pas satisfaite au budget de {', '.join(failing)} (les employés déjà "
               "suspects monopolisent une file trop courte) ; " if failing else "**Réserves** : ")
            + "la règle parlait d'« alertes par jour », identiques par construction ; la charge est mesurée en "
            "nouvelles enquêtes, mesure définie après une première lecture du test ; l'écart n'a pas été testé "
            "statistiquement (`results/risque_employe.md`)."
        )

# --- HS3 --------------------------------------------------------------------
with st.container(border=True):
    st.markdown("### HS3 — Le retour de l'analyste améliore la détection au fil du temps")
    st.markdown("Règle : *sur le test, le modèle mis à jour dépasse le modèle figé, avec un écart significatif (test apparié).*")
    scen, ltests = loop["scenarios"], loop["tests"]
    if scen.empty or ltests.empty:
        st.warning("Résultats absents. Lancez `python -m experiments.run_boucle_analyste`.")
    else:
        main = ltests[ltests["comparaison"].str.startswith("2.")].set_index("portee")
        overall = main.loc["toutes les journées"]
        new_ones = main.loc["initiés non encore confirmés"]
        significant = overall["ic_bas"] > 0
        st.markdown(":green-badge[Confirmée]" if significant and new_ones["ic_bas"] > 0
                    else ":orange-badge[Partiellement confirmée]" if significant else ":gray-badge[Non confirmée]")
        names = {"scenario": "Scénario", "reentrainements": "Réentraînements", "auc_pr": "AUC-PR",
                 "auc_pr_non_confirmes": "AUC-PR (non confirmés)", "inities_detectes": "Initiés détectés", "inities": "Initiés"}
        st.dataframe(fr_table(scen[list(names)].rename(columns=names), decimals=4,
                              integers=("Réentraînements", "Initiés détectés", "Initiés")), hide_index=True, width="stretch")
        st.markdown("\n".join([
            f"- Toutes les journées : écart {fr(overall['ecart_auc_pr'])} [IC 95 % {fr(overall['ic_bas'])} ; "
            f"{fr(overall['ic_haut'])}], p = {fr(overall['p'])}.",
            f"- Initiés non encore confirmés : écart {fr(new_ones['ecart_auc_pr'])} [IC 95 % {fr(new_ones['ic_bas'])} ; "
            f"{fr(new_ones['ic_haut'])}], p = {fr(new_ones['p'])}.",
        ]))
        cold = loop["cold"]
        cold_test = cold[cold["partition"].eq("test")] if not cold.empty else cold
        st.markdown(
            "**Lecture.** Le modèle réentraîné chaque semaine dépasse le modèle figé, et l'écart est significatif. "
            "**Réserves** : le gain vient surtout d'initiés déjà démasqués ; sur les initiés que l'analyste n'a pas "
            "encore trouvés, il n'est pas démontré. "
            + (f"Sans aucun incident connu, la meilleure règle de démarrage ne détecte que "
               f"{int(cold_test.iloc[0]['inities_detectes'])} initiés sur {int(cold_test.iloc[0]['inities'])}, comme "
               "Isolation Forest seule. " if not cold_test.empty else "")
            + "Le gain suppose un analyste fiable : il se maintient avec 5 % de verdicts erronés, tombe à +0,010 "
              "(non significatif) avec 10 % et disparaît avec 20 % (`results/analyste_imparfait.md`)."
        )
        download_table(scen, "boucle_analyste_scenarios")
