"""Second niveau de l'approche : le risque par employé.

Le premier niveau note chaque journée-utilisateur (score = rang centile par
rapport à la validation, cf. `src/approche_ueba.py`). Le second niveau cumule,
pour chaque employé, ses scores des ``k`` dernières journées actives, jour
compris : l'analyste reçoit chaque jour une file d'employés plutôt qu'une file
de journées isolées.

Le risque d'un jour n'utilise que ce jour et les jours antérieurs du même
employé : aucune information future (test anti-fuite dans
`tests/test_risque_employe.py`). Les agrégations et fenêtres candidates sont
fixées à l'avance ; leur choix se fait sur la validation
(`experiments/run_risque_employe.py`).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

AGREGATIONS: tuple[str, ...] = ("moyenne", "maximum", "ewma", "comptage")
FENETRES: tuple[int, ...] = (3, 5, 7, 10)


def risque_employe(journees: pd.DataFrame, agregation: str, k: int, seuil: float = 0.986) -> pd.Series:
    """Risque de chaque employé à chaque journée, à partir de la colonne `score`.

    - ``moyenne`` : moyenne des k derniers scores ;
    - ``maximum`` : plus haut des k derniers scores ;
    - ``ewma`` : moyenne exponentielle (portée k), qui pèse davantage les jours récents ;
    - ``comptage`` : nombre de journées au-dessus de ``seuil`` parmi les k dernières,
      départagé par la moyenne (le comptage seul crée beaucoup d'ex aequo).

    Retourne une série alignée sur l'index de ``journees``.
    """
    if agregation not in AGREGATIONS:
        raise ValueError(f"Agrégation inconnue : {agregation}")
    if k < 1:
        raise ValueError("La fenêtre doit compter au moins une journée.")
    ordre = journees.sort_values(["user", "date"], kind="stable")
    groupes = ordre.groupby("user", sort=False)["score"]
    if agregation == "moyenne":
        r = groupes.transform(lambda s: s.rolling(k, min_periods=1).mean())
    elif agregation == "maximum":
        r = groupes.transform(lambda s: s.rolling(k, min_periods=1).max())
    elif agregation == "ewma":
        r = groupes.transform(lambda s: s.ewm(span=k, adjust=True).mean())
    else:
        au_dessus = (ordre["score"] >= seuil).astype(float).groupby(ordre["user"], sort=False)
        compte = au_dessus.transform(lambda s: s.rolling(k, min_periods=1).sum())
        moyenne = groupes.transform(lambda s: s.rolling(k, min_periods=1).mean())
        r = compte + moyenne / (k + 1.0)
    return r.reindex(journees.index)


def file_du_jour(journees: pd.DataFrame, colonne: str, budget: int, graine: int = 42) -> np.ndarray:
    """Marque, chaque jour, les ``budget`` employés au plus fort ``colonne``
    (ex aequo départagés au hasard, graine fixe)."""
    hasard = np.random.default_rng(graine).random(len(journees))
    ordre = journees.assign(_h=hasard).sort_values(["date", colonne, "_h"], ascending=[True, False, False])
    rang = ordre.groupby("date").cumcount()
    return (rang < budget).reindex(journees.index).to_numpy()


def nouvelles_enquetes(journees: pd.DataFrame, alerte: np.ndarray, delai: int = 7) -> np.ndarray:
    """Charge réelle de l'analyste : une alerte n'ouvre une nouvelle enquête que
    si le même employé n'a pas déjà été alerté dans les ``delai`` jours
    précédents ; sinon elle complète l'enquête en cours."""
    a = journees.loc[alerte, ["user", "date"]].sort_values(["user", "date"])
    ecart = a.groupby("user")["date"].diff().dt.days
    nouvelle = ecart.isna() | (ecart > delai)
    out = np.zeros(len(journees), dtype=bool)
    out[journees.index.get_indexer(a.index[nouvelle.to_numpy()])] = True
    return out


def mesures_charge(journees: pd.DataFrame, alerte: np.ndarray, delai: int = 7) -> dict[str, float]:
    """Nouvelles enquêtes par jour, part des enquêtes ouvertes sur un initié et
    nombre d'employés distincts à examiner sur la période."""
    enquete = nouvelles_enquetes(journees, alerte, delai)
    initiés = set(journees.loc[journees["label"] == 1, "user"])
    n = int(enquete.sum())
    return {
        "enquetes_par_jour": n / max(1, journees["date"].nunique()),
        "precision_enquete": float(journees.loc[enquete, "user"].isin(initiés).sum() / max(1, n)),
        "employes_distincts": int(journees.loc[alerte, "user"].nunique()),
    }


def mesures_file(journees: pd.DataFrame, alerte: np.ndarray) -> dict[str, float]:
    """Mesures d'une file d'alertes : charge, précision (journée et employé),
    rappel, initiés détectés et délai depuis le premier acte malveillant."""
    lab = journees["label"].to_numpy() == 1
    initiés = set(journees.loc[lab, "user"])
    est_initie = journees["user"].isin(initiés).to_numpy()
    n_alertes = int(alerte.sum())
    premier_acte = journees[lab].groupby("user")["date"].min()
    alertes_malv = journees[alerte & lab].groupby("user")["date"].min()
    delais = (alertes_malv.reindex(premier_acte.index) - premier_acte).dt.days
    avant = journees[alerte & est_initie].merge(premier_acte.rename("premier"), left_on="user", right_index=True)
    return {
        "alertes_par_jour": n_alertes / max(1, journees["date"].nunique()),
        "precision_journee": float((alerte & lab).sum() / max(1, n_alertes)),
        "precision_employe": float((alerte & est_initie).sum() / max(1, n_alertes)),
        "rappel_journees": float((alerte & lab).sum() / max(1, lab.sum())),
        "inities_detectes": int(alertes_malv.index.nunique()),
        "inities": len(initiés),
        "delai_median_jours": float(delais.median()) if delais.notna().any() else float("nan"),
        "inities_alertes_avant_acte": int(avant.loc[avant["date"] < avant["premier"], "user"].nunique()),
    }
