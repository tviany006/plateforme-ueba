"""
Métriques d'évaluation (cf. mémoire, chapitre 1, section 1.1-I-4).

L'AUC-PR est préférée à l'AUC-ROC pour comparer les modèles (Yuan et Wu, 2021,
cité au chapitre 2) : elle reste discriminante malgré le déséquilibre extrême
entre comportements normaux et malveillants.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_all_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float]:
    y_pred = (scores >= threshold).astype(int)
    if y_true.sum() == 0:
        # Aucun positif dans cette fenêtre : les métriques de classement restent
        # calculables, celles fondées sur le rappel n'ont pas de sens.
        return {
            "auc_pr": float("nan"), "auc_roc": float("nan"),
            "precision": float("nan"), "recall": float("nan"),
            "f1": float("nan"), "f2": float("nan"),
            "false_positive_rate": float(np.mean(y_pred)) if len(y_pred) else float("nan"),
            "false_negative_rate": float("nan"),
            "precision_at_10": float("nan"),
            "precision_at_50": float("nan"),
        }
    negatives = int((y_true == 0).sum())
    positives = int((y_true == 1).sum())
    false_positives = int(((y_pred == 1) & (y_true == 0)).sum())
    false_negatives = int(((y_pred == 0) & (y_true == 1)).sum())
    return {
        "auc_pr": average_precision_score(y_true, scores),
        "auc_roc": roc_auc_score(y_true, scores),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "f2": fbeta_score(y_true, y_pred, beta=2, zero_division=0),
        "false_positive_rate": false_positives / negatives if negatives else float("nan"),
        "false_negative_rate": false_negatives / positives,
        "precision_at_10": precision_at_k(y_true, scores, k=10),
        "precision_at_50": precision_at_k(y_true, scores, k=50),
    }


def precision_at_k(y_true: np.ndarray, scores: np.ndarray, k: int = 10) -> float:
    """Precision@K : parmi les K observations au score le plus élevé, quelle
    proportion sont réellement des menaces ? Métrique directement opérationnelle
    pour un analyste SOC qui ne peut investiguer qu'un nombre limité d'alertes.

    Les ex aequo au K-ième score sont départagés par leur espérance (tirage
    aléatoire uniforme parmi eux) plutôt que par l'ordre arbitraire d'argsort :
    sinon un bloc de scores identiques rend la métrique non reproductible.
    """
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=float)
    if len(scores) == 0:
        return float("nan")
    k = min(k, len(scores))
    kth = np.sort(scores)[-k]
    above = scores > kth
    tied = scores == kth
    n_above = int(above.sum())
    expected_tp = float(y_true[above].sum()) + (k - n_above) * float(y_true[tied].mean())
    return expected_tp / k


def select_threshold(
    y_true: np.ndarray, scores: np.ndarray, metric: str = "f2", n_candidates: int = 200
) -> tuple[float, float]:
    """Choisit, sur la validation, le seuil qui maximise `metric`.

    Les candidats sont des quantiles des scores de validation (moitié haute,
    resserrés vers la queue), ce qui s'adapte à l'échelle de chaque modèle au
    lieu d'imposer une grille fixe qui sature sur sa borne.
    """
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=float)
    if np.unique(y_true).size < 2:
        raise ValueError("La validation doit contenir les deux classes pour choisir le seuil.")
    levels = 1.0 - np.geomspace(0.5, 1.0 / max(len(scores), 2), n_candidates)
    candidates = np.unique(np.quantile(scores, levels))
    best = max(
        ((float(compute_all_metrics(y_true, scores, t)[metric]), float(t)) for t in candidates),
        key=lambda item: (item[0], item[1]),
    )
    return best[1], best[0]


def threshold_at_fpr(y_true: np.ndarray, scores: np.ndarray, target_fpr: float) -> float:
    """Seuil dont le taux de faux positifs, mesuré sur les négatifs fournis
    (validation), ne dépasse pas `target_fpr`."""
    negatives = np.sort(np.asarray(scores, dtype=float)[np.asarray(y_true) == 0])
    if len(negatives) == 0:
        return float("inf")
    allowed = int(np.floor(target_fpr * len(negatives)))
    if allowed == 0:
        return float(np.nextafter(negatives[-1], np.inf))
    return float(np.nextafter(negatives[-allowed - 1], np.inf))


def bootstrap_by_user(
    y_true: np.ndarray,
    scores: np.ndarray,
    users: np.ndarray,
    threshold: float,
    metrics: tuple[str, ...] = ("auc_pr", "recall", "precision", "f2"),
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, tuple[float, float]]:
    """Intervalles de confiance percentiles par rééchantillonnage des
    utilisateurs (et non des journées) : les journées d'un même utilisateur
    sont corrélées, et le test ne contient qu'une vingtaine d'initiés."""
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=float)
    users = np.asarray(users)
    unique_users, inverse = np.unique(users, return_inverse=True)
    rows_by_user = [np.flatnonzero(inverse == i) for i in range(len(unique_users))]
    rng = np.random.default_rng(seed)
    samples: dict[str, list[float]] = {name: [] for name in metrics}
    for _ in range(n_boot):
        drawn = rng.integers(0, len(unique_users), len(unique_users))
        idx = np.concatenate([rows_by_user[i] for i in drawn])
        values = compute_all_metrics(y_true[idx], scores[idx], threshold)
        for name in metrics:
            samples[name].append(values[name])
    return {
        name: (
            float(np.nanpercentile(values, 100 * alpha / 2)),
            float(np.nanpercentile(values, 100 * (1 - alpha / 2))),
        )
        for name, values in samples.items()
    }


def confusion_counts(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, int]:
    y_pred = (scores >= threshold).astype(int)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn}


def holm_adjust(p_values: np.ndarray, alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Correction de Holm-Bonferroni pour une famille de tests.

    Les p-valeurs sont triées par ordre croissant ; la i-ème (rang 0) est
    multipliée par (m − i), puis on impose la monotonie (maximum cumulé) et on
    borne à 1. Renvoie les p-valeurs ajustées (dans l'ordre d'origine) et le
    masque des tests rejetés au seuil `alpha`. Contrôle le risque de déclarer
    au moins une fausse différence (FWER), sans hypothèse d'indépendance.
    """
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    if m == 0:
        return p.copy(), np.zeros(0, dtype=bool)
    order = np.argsort(p, kind="stable")
    adjusted_sorted = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * p[order]))
    adjusted = np.empty(m)
    adjusted[order] = adjusted_sorted
    return adjusted, adjusted <= alpha
