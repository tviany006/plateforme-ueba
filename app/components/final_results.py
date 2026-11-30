"""Chargement des résultats finaux (phase 1) pour l'application.

L'application ne calcule aucune métrique : elle lit uniquement les fichiers
produits par les scripts de `experiments/` dans `results/`. Chaque fonction
renvoie un DataFrame vide si le fichier n'existe pas encore.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import RESULTS_DIR

# Jeux rapportés (CLAUDE.md, décision n° 6) et libellés d'affichage.
FEATURE_SET_LABELS = {
    "base": "base — 12 variables (référence)",
    "base_robust": "base_robust — sans volume web (contrôle)",
    "ueba_robust": "ueba_robust — UEBA sans volume web (principal)",
}
MAIN_FEATURE_SET = "ueba_robust"
FINAL_LABEL = "Modèle final (ensemble pondéré)"
COMPONENT_NAMES = {"xgboost": "XGBoost", "lstm": "LSTM", "gru": "GRU"}


@st.cache_data(show_spinner=False)
def final_weights() -> dict[str, float]:
    """Poids (xgboost, lstm, gru) du modèle final, choisis sur la validation."""
    path = RESULTS_DIR / f"final_model_scores_{MAIN_FEATURE_SET}.parquet"
    if not path.exists():
        return {}
    columns = [f"weight_{name}" for name in COMPONENT_NAMES]
    row = pd.read_parquet(path, columns=columns).iloc[0]
    return {name: float(row[f"weight_{name}"]) for name in COMPONENT_NAMES}


def final_model_composition() -> str:
    """Composition lisible du modèle final, par exemple « XGBoost seul » ou
    « 0,9 XGBoost + 0,1 GRU »."""
    weights = {name: w for name, w in final_weights().items() if w > 0}
    if not weights:
        return "ensemble pondéré"
    if len(weights) == 1:
        return f"{COMPONENT_NAMES[next(iter(weights))]} seul"
    return " + ".join(f"{w:.1f}".replace(".", ",") + f" {COMPONENT_NAMES[n]}" for n, w in weights.items())


def final_model_label() -> str:
    return f"Modèle final ({final_model_composition()})"


def _read(name: str) -> pd.DataFrame:
    path = RESULTS_DIR / name
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


# Les quatre modèles candidats de l'approche (mémoire, version 2) ; les sept autres
# sont une vérification complémentaire (annexe du mémoire).
CANDIDATES = {"xgboost": "XGBoost", "random_forest": "Random Forest", "lstm": "LSTM",
              "isolation_forest": "Isolation Forest"}
MODEL_DISPLAY = {**CANDIDATES, "gru": "GRU", "mlp": "MLP", "svm": "SVM", "logistic_regression": "Régression logistique",
                 "autoencoder": "Autoencodeur", "lof": "LOF", "one_class_svm": "One-Class SVM"}


def model_display(name: str) -> str:
    """Nom lisible d'un modèle ; garde un éventuel complément entre parenthèses."""
    base, sep, rest = str(name).partition(" (")
    return MODEL_DISPLAY.get(base, base) + (f" ({rest}" if sep else "")


def markdown_table(name: str, section: str) -> pd.DataFrame:
    """Lit le tableau Markdown qui suit le titre « ## … section … » dans ``results/<name>``."""
    path = RESULTS_DIR / name
    if not path.exists():
        return pd.DataFrame()
    lines = path.read_text(encoding="utf-8").splitlines()
    try:
        start = next(i for i, line in enumerate(lines) if line.startswith("## ") and section in line)
    except StopIteration:
        return pd.DataFrame()
    rows = []
    for line in lines[start + 1:]:
        if line.startswith("## "):
            break
        if line.startswith("|"):
            rows.append([c.strip() for c in line.strip().strip("|").split("|")])
    if len(rows) < 3:
        return pd.DataFrame()
    frame = pd.DataFrame(rows[2:], columns=rows[0])
    for column in frame.columns:
        try:
            frame[column] = pd.to_numeric(frame[column])
        except (ValueError, TypeError):
            pass
    return frame


@st.cache_data(show_spinner=False)
def employee_level() -> pd.DataFrame:
    """Niveau employé : grille de validation et comparaison au test (`results/risque_employe.parquet`)."""
    return _read("risque_employe.parquet")


@st.cache_data(show_spinner=False)
def random_forest_full() -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Analyse de sensibilité : Random Forest sur toutes les journées (graines et tests
    appariés) et XGBoost sur les mêmes 10 graines (validation et test)."""
    return ({"seeds": _read("random_forest_complet.parquet"), "tests": _read("random_forest_complet_tests.parquet")},
            _read("xgboost_graines_validation.parquet"))


@st.cache_data(show_spinner=False)
def analyst_loop() -> dict[str, pd.DataFrame]:
    """Boucle de l'analyste et démarrage sans incident connu, avec leurs tests appariés."""
    return {
        "scenarios": _read("boucle_analyste.parquet"),
        "tests": markdown_table("boucle_analyste.md", "Tests appariés"),
        "cold": _read("demarrage_froid.parquet"),
        "cold_tests": markdown_table("demarrage_froid.md", "Test apparié"),
    }


@st.cache_data(show_spinner="Chargement de la table jour-utilisateur…")
def daily_features() -> pd.DataFrame:
    """Table jour-utilisateur en cache (`results/daily_features_cert.parquet`).

    L'application la lit telle quelle : elle ne la reconstruit jamais et
    n'écrit rien dans `results/`."""
    return _read("daily_features_cert.parquet")


@st.cache_data(show_spinner=False)
def seed_stability(feature_set: str) -> pd.DataFrame:
    """Moyenne, écart-type, min et max sur 10 graines, par modèle."""
    runs = _read(f"seed_stability_{feature_set}.parquet")
    if runs.empty:
        return runs
    metrics = ["auc_pr", "recall_at_fpr_0.01", "f2", "precision", "recall"]
    summary = runs.groupby("model")[metrics].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary["auc_pr_min"] = runs.groupby("model")["auc_pr"].min()
    summary["auc_pr_max"] = runs.groupby("model")["auc_pr"].max()
    summary["n_seeds"] = runs.groupby("model").size()
    return summary.reset_index().sort_values("auc_pr_mean", ascending=False)


@st.cache_data(show_spinner=False)
def ensemble_metrics() -> pd.DataFrame:
    """Modèles réglés moyennés sur 5 graines et ensembles (fenêtre 10 jours)."""
    return _read("tuned_paired_ensemble_metrics.parquet")


@st.cache_data(show_spinner=False)
def ensemble_tests() -> pd.DataFrame:
    return _read("tuned_paired_ensemble_tests.parquet")


@st.cache_data(show_spinner=False)
def final_field(feature_set: str = MAIN_FEATURE_SET) -> pd.DataFrame:
    return _read(f"final_model_field_{feature_set}.parquet")


@st.cache_data(show_spinner=False)
def final_scenarios(feature_set: str = MAIN_FEATURE_SET) -> pd.DataFrame:
    return _read(f"final_model_scenarios_{feature_set}.parquet")


@st.cache_data(show_spinner=False)
def final_scores(feature_set: str = MAIN_FEATURE_SET) -> pd.DataFrame:
    """Scores du test (rangs) et seuils de validation du modèle final."""
    return _read(f"final_model_scores_{feature_set}.parquet")


@st.cache_data(show_spinner=False)
def final_walk_forward(feature_set: str = MAIN_FEATURE_SET) -> pd.DataFrame:
    return _read(f"final_walk_forward_{feature_set}.parquet")


@st.cache_data(show_spinner=False)
def shap_best(feature_set: str) -> pd.DataFrame:
    return _read(f"shap_best_{feature_set}.parquet")


@st.cache_data(show_spinner=False)
def confusion_best(feature_set: str) -> pd.DataFrame:
    return _read(f"confusion_best_{feature_set}.parquet")


def final_model_headline() -> dict[str, float] | None:
    """Chiffres clés du modèle final sur le jeu principal, ou None si absents."""
    metrics = ensemble_metrics()
    field = final_field()
    if metrics.empty or field.empty:
        return None
    main = metrics[metrics["feature_set"].eq(MAIN_FEATURE_SET)].set_index("score")
    at_fpr = field[field["score"].eq("modèle final") & field["regle"].str.startswith("seuil")].iloc[0]
    return {
        "auc_pr_final": float(main.loc["ensemble pondéré", "auc_pr"]),
        "auc_pr_xgboost": float(main.loc["xgboost", "auc_pr"]),
        "auc_pr_lstm": float(main.loc["lstm", "auc_pr"]),
        "prevalence": float(main.loc["xgboost", "n_positive"] / main.loc["xgboost", "n_rows"]),
        "n_positive": int(main.loc["xgboost", "n_positive"]),
        "n_rows": int(main.loc["xgboost", "n_rows"]),
        "alerts_per_day": float(at_fpr["alertes_par_jour_moy"]),
        "precision": float(at_fpr["precision"]),
        "recall": float(at_fpr["rappel_journees"]),
        "insiders_detected": int(at_fpr["inities_detectes"]),
        "insiders_total": int(at_fpr["inities_test"]),
        "median_delay": float(at_fpr["delai_median_jours"]),
    }


@st.cache_data(show_spinner=False)
def paired_tests_default() -> pd.DataFrame:
    """Tests appariés du benchmark par défaut (une graine), dont l'ablation UEBA."""
    return _read("paired_tests.parquet")


@st.cache_data(show_spinner=False)
def benchmark(feature_set: str) -> pd.DataFrame:
    """Benchmark des 11 modèles, paramètres par défaut, une graine."""
    return _read("full_model_comparison.parquet" if feature_set == "base"
                 else f"full_model_comparison_{feature_set}.parquet")


@st.cache_data(show_spinner=False)
def web_volume() -> dict[str, pd.DataFrame]:
    return {
        "stability": _read("web_volume_stability.parquet"),
        "rules": _read("web_volume_rules.parquet"),
        "shap": _read("web_volume_shap.parquet"),
    }


@st.cache_data(show_spinner=False)
def hyperparam_search(tag: str) -> pd.DataFrame:
    """Résumé Optuna : défaut contre meilleur essai, par modèle (`tag` = jeu ou jeu_w<taille>)."""
    import json

    path = RESULTS_DIR / f"hyperparam_search_{tag}.json"
    if not path.exists():
        return pd.DataFrame()
    data = json.loads(path.read_text(encoding="utf-8"))
    return pd.DataFrame([
        {"model": model, "defaut": v["default_validation_auc_pr"], "optuna": v["validation_auc_pr"],
         "gain": v["validation_auc_pr"] - v["default_validation_auc_pr"], "essais": v["n_trials"],
         "minutes": v["search_seconds"] / 60, "parametres": json.dumps(v["params"], ensure_ascii=False, default=str)}
        for model, v in data.items()
    ]).sort_values("optuna", ascending=False)


@st.cache_data(show_spinner=False)
def learning_curves(feature_set: str) -> pd.DataFrame:
    return _read(f"learning_curves_{feature_set}.parquet")


@st.cache_data(show_spinner=False)
def final_pr_curves() -> pd.DataFrame:
    return _read("final_model_pr_curves.parquet")


@st.cache_data(show_spinner=False)
def final_tradeoff() -> pd.DataFrame:
    return _read("final_model_tradeoff.parquet")


@st.cache_data(show_spinner=False)
def split_summary() -> pd.DataFrame:
    return _read("split_summary.parquet")


@st.cache_data(show_spinner=False)
def final_extras(feature_set: str = MAIN_FEATURE_SET) -> dict[str, pd.DataFrame]:
    """Analyses complémentaires du modèle final (run_final_model_extras)."""
    names = ("ci", "timings", "pre_attack", "pre_attack_features", "label_scarcity")
    return {name: _read(f"final_model_{name}_{feature_set}.parquet") for name in names}
