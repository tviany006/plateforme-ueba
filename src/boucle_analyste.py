"""Boucle de retour de l'analyste, simulée sur la période de test.

Chaque jour, l'analyste reçoit la file des ``budget`` journées au plus fort
score et apprend, pour celles-là seulement, si elles sont malveillantes (la
simulation lui révèle l'étiquette réelle). Ces journées étiquetées s'ajoutent
à l'apprentissage, et le modèle est réentraîné à la fin de chaque période de
``frequence`` jours. Les journées non alertées ne révèlent rien.

Chaque journée est notée par le modèle disponible CE jour-là : un modèle
réentraîné n'a vu que des étiquettes de journées antérieures (test anti-fuite
dans `tests/test_boucle_analyste.py`). Le score est le rang par rapport aux
scores de validation du modèle en service.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from src.protocol import rank_against
from src.risque_employe import file_du_jour

Part = dict[str, np.ndarray]


def simuler(
    entrainer: Callable[[np.ndarray, np.ndarray], object],
    validation: Part,
    test: Part,
    base: Part | None,
    budget: int = 5,
    frequence: int = 7,
    mise_a_jour: bool = True,
    modele_initial: object | None = None,
    min_positifs: int = 1,
    historique_presume_normal: np.ndarray | None = None,
    taux_erreur: float = 0.0,
    graine_erreur: int = 0,
) -> pd.DataFrame:
    """Rejoue le test période par période.

    ``base`` : données étiquetées connues au départ (l'entraînement), ou None
    pour un démarrage sans aucun incident connu ; il faut alors fournir
    ``modele_initial`` (par exemple une Isolation Forest).
    ``entrainer(X, y)`` renvoie un modèle doté de ``raw_score(X)``.
    ``min_positifs`` : nombre de journées malveillantes confirmées requis avant
    de quitter le modèle initial.
    ``historique_presume_normal`` : journées passées sans étiquette, traitées
    comme normales (la prévalence est de quelques pour mille) et ajoutées à
    l'apprentissage ; seulement sans ``base``.
    ``taux_erreur`` : probabilité que l'analyste se trompe sur une journée
    examinée (l'étiquette transmise au réentraînement est alors inversée) ;
    0 = analyste parfait. Les mesures restent calculées sur les vraies
    étiquettes.
    """
    if not 0.0 <= taux_erreur <= 1.0:
        raise ValueError("Le taux d'erreur doit être compris entre 0 et 1.")
    rng_erreur = np.random.default_rng(graine_erreur)
    if base is None and modele_initial is None:
        raise ValueError("Sans données de départ, il faut un modèle initial.")
    if base is not None and historique_presume_normal is not None:
        raise ValueError("L'historique présumé normal ne s'emploie que sans données étiquetées.")
    if base is not None:
        X0, y0 = base["X"], base["y"]
    elif historique_presume_normal is not None:
        X0 = historique_presume_normal
        y0 = np.zeros(len(X0), dtype=int)
    else:
        X0, y0 = np.empty((0, test["X"].shape[1]), dtype=np.float32), np.empty(0, dtype=int)
    modele = modele_initial if modele_initial is not None else entrainer(X0, y0)
    reference = np.sort(np.asarray(modele.raw_score(validation["X"]), dtype=float))

    dates = pd.to_datetime(test["date"])
    debut = dates.min()
    periode = ((dates - debut).days // frequence).to_numpy()
    frame = pd.DataFrame({"user": test["user"], "date": dates, "label": test["y"]})
    frame["score"] = np.nan
    frame["alerte"] = False
    frame["periode"] = periode
    frame["version"] = 0
    revele_X, revele_y = [], []
    version = 0
    for p in np.unique(periode):
        idx = np.flatnonzero(periode == p)
        frame.loc[idx, "score"] = rank_against(reference, np.asarray(modele.raw_score(test["X"][idx]), dtype=float))
        frame.loc[idx, "version"] = version
        sous = frame.loc[idx]
        alerte = file_du_jour(sous, "score", budget)
        frame.loc[idx[alerte], "alerte"] = True
        revele_X.append(test["X"][idx[alerte]])
        verdicts = test["y"][idx[alerte]].copy()
        if taux_erreur > 0:
            erreurs = rng_erreur.random(len(verdicts)) < taux_erreur
            verdicts[erreurs] = 1 - verdicts[erreurs]
        revele_y.append(verdicts)
        if not mise_a_jour:
            continue
        X = np.concatenate([X0, *revele_X])
        y = np.concatenate([y0, *revele_y])
        positifs_confirmes = int(np.concatenate(revele_y).sum())
        if np.unique(y).size == 2 and (base is not None or positifs_confirmes >= min_positifs):
            modele = entrainer(X, y)
            reference = np.sort(np.asarray(modele.raw_score(validation["X"]), dtype=float))
            version += 1
    return frame


def sans_confirmes(frame: pd.DataFrame) -> pd.Series:
    """Masque des journées dont l'employé n'a pas encore été confirmé initié par
    l'analyste (première alerte sur une journée malveillante). Les journées
    suivantes d'un initié déjà démasqué sont retirées : le détecter de nouveau
    n'apporte plus rien."""
    confirme = frame[frame["alerte"] & (frame["label"] == 1)].groupby("user")["date"].min()
    seuil = frame["user"].map(confirme)
    return seuil.isna() | (frame["date"] <= seuil)
