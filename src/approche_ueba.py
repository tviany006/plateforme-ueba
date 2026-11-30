"""L'approche d'analyse comportementale proposée, sous forme d'outil réutilisable.

Elle enchaîne ce que le mémoire a établi :
1. les variables UEBA du jeu `ueba_robust` (écarts au profil personnel, aux
   horaires, aux pairs et au contenu, sans volume web) ;
2. le modèle retenu par la validation : XGBoost avec sa configuration Optuna,
   moyenné sur 5 graines ;
3. un score situé par rapport à la distribution de VALIDATION (rang centile),
   calcul utilisable en production puisqu'il n'a besoin d'aucune journée future ;
4. des seuils fixés sur la validation pour un taux de faux positifs visé, qui
   donnent un niveau de priorité ;
5. l'explication de chaque alerte par les variables qui y contribuent le plus
   (valeurs de Shapley calculées par XGBoost).

Utilisation :
    approche = ApprocheUEBA().entrainer()       # une fois, sur l'entraînement
    approche.enregistrer()                      # models_checkpoints/approche_ueba/
    approche = ApprocheUEBA.charger()
    alertes = approche.alertes(journees_du_jour)

Aucun choix n'est fait sur le test : l'entraînement n'utilise que la partition
d'entraînement, et la validation fixe la distribution de référence et les seuils.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.config import ROOT_DIR
from src.data.feature_sets import FEATURE_SETS
from src.evaluation.metrics import threshold_at_fpr
from src.protocol import ENSEMBLE_SEEDS, fit_model, load_parts, rank_against, tuned_params

CHECKPOINT_DIR = ROOT_DIR / "models_checkpoints" / "approche_ueba"
FEATURE_SET = "ueba_robust"
# Taux de faux positifs visés (validation) et niveau de priorité associé, du plus strict au plus large.
NIVEAUX = (("critique", 0.001), ("élevée", 0.01), ("à surveiller", 0.05))

SUFFIXES = (
    ("_ratio_med", "par rapport à sa médiane habituelle"),
    ("_z30", "par rapport à ses 30 dernières journées"),
    ("_peer_dev", "par rapport à ses pairs"),
)
NOMS = {
    "n_logon": "connexions", "n_logoff": "déconnexions", "n_pcs_used": "postes utilisés",
    "ratio_off_hours_logon": "connexions hors heures ouvrées",
    "n_device_connect": "branchements USB", "n_device_disconnect": "retraits USB",
    "n_http_distinct_domains": "sites web distincts", "n_email": "courriels",
    "total_email_size": "taille des courriels", "n_attachments": "pièces jointes",
    "n_file_events": "copies de fichiers sur clé", "first_logon_hour": "heure de première connexion",
    "last_activity_hour": "heure de dernière activité", "early_start_hours": "arrivée plus tôt que d'habitude",
    "late_end_hours": "départ plus tard que d'habitude",
    "n_device_outside_personal_hours": "USB hors de ses horaires",
    "n_http_job_search": "visites de sites d'emploi", "n_http_file_sharing": "sites de partage de fichiers",
    "n_http_leak": "sites de divulgation", "n_email_external": "courriels externes",
    "n_email_external_attachments": "courriels externes avec pièce jointe",
    "n_file_executable": "fichiers exécutables", "n_file_archive": "archives",
}


def libelle(variable: str) -> str:
    """Nom lisible d'une variable, par exemple « retraits USB par rapport à sa médiane habituelle »."""
    for suffix, texte in SUFFIXES:
        if variable.endswith(suffix):
            base = variable[: -len(suffix)]
            return f"{NOMS.get(base, base)} {texte}"
    return NOMS.get(variable, variable)


@dataclass
class ApprocheUEBA:
    feature_set: str = FEATURE_SET
    seeds: tuple[int, ...] = ENSEMBLE_SEEDS
    variables: list[str] = field(default_factory=list)
    params: dict = field(default_factory=dict)
    reference: np.ndarray | None = None          # scores bruts de validation, triés
    seuils: dict[str, float] = field(default_factory=dict)   # niveau -> seuil de rang
    controle: dict[str, float] = field(default_factory=dict)
    modeles: list = field(default_factory=list, repr=False)

    # ------------------------------------------------------------------
    def entrainer(self, parts=None) -> "ApprocheUEBA":
        """Entraîne XGBoost sur l'entraînement (5 graines), puis fixe sur la
        validation la distribution de référence et les seuils."""
        parts = parts or load_parts(self.feature_set)
        train, validation, test = parts.daily
        self.variables = list(FEATURE_SETS[self.feature_set])
        self.params, _ = tuned_params("xgboost", self.feature_set)
        self.modeles = [fit_model("xgboost", self.params, train, validation, seed) for seed in self.seeds]
        brut_val = self.score_brut(validation["X"])
        self.reference = np.sort(brut_val)
        rang_val = rank_against(self.reference, brut_val)
        self.seuils = {nom: threshold_at_fpr(validation["y"], rang_val, tfp) for nom, tfp in NIVEAUX}
        # Contrôle a posteriori (lecture seule) : performance sur la validation et sur le test.
        rang_test = self.scorer(test["X"])
        y_test = np.asarray(test["y"])
        alerte = rang_test >= self.seuils["élevée"]
        self.controle = {
            "auc_pr_validation": float(average_precision_score(validation["y"], brut_val)),
            "auc_pr_test": float(average_precision_score(y_test, rang_test)),
            "tfp_test_seuil_1pct": float((alerte & (y_test == 0)).sum() / max(1, (y_test == 0).sum())),
            "rappel_test_seuil_1pct": float((alerte & (y_test == 1)).sum() / max(1, (y_test == 1).sum())),
        }
        return self

    # ------------------------------------------------------------------
    def score_brut(self, X: np.ndarray) -> np.ndarray:
        """Probabilité moyenne des 5 modèles."""
        X = np.asarray(X, dtype=np.float32)
        return np.mean([np.asarray(m.raw_score(X), dtype=float) for m in self.modeles], axis=0)

    def scorer(self, X: np.ndarray) -> np.ndarray:
        """Score de risque : rang centile par rapport à la validation (0 à 1)."""
        if self.reference is None:
            raise RuntimeError("L'approche n'est pas entraînée : appelez entrainer() ou charger().")
        return rank_against(self.reference, self.score_brut(X))

    def contributions(self, X: np.ndarray) -> np.ndarray:
        """Contributions de Shapley moyennes des 5 modèles (une colonne par variable)."""
        from xgboost import DMatrix

        matrice = DMatrix(np.asarray(X, dtype=np.float32))
        valeurs = [m._model.get_booster().predict(matrice, pred_contribs=True)[:, :-1] for m in self.modeles]
        return np.mean(valeurs, axis=0)

    def niveau(self, rang: float) -> str:
        for nom, _ in NIVEAUX:
            if rang >= self.seuils[nom]:
                return nom
        return "aucune alerte"

    def alertes(self, journees: pd.DataFrame, niveau_min: str = "élevée", top: int = 3) -> pd.DataFrame:
        """Alertes d'un ensemble de journées (colonnes `user`, `date` et variables
        du jeu), triées par score, avec leur niveau et les variables qui y
        contribuent le plus."""
        if journees.empty:
            return pd.DataFrame(columns=["user", "date", "score", "niveau", "variables"])
        X = journees[self.variables].to_numpy(dtype=np.float32)
        rang = self.scorer(X)
        ordre = [nom for nom, _ in NIVEAUX]
        retenus = np.flatnonzero(rang >= self.seuils[niveau_min])
        out = journees.iloc[retenus][["user", "date"]].copy()
        out["score"] = rang[retenus]
        out["niveau"] = [self.niveau(r) for r in rang[retenus]]
        if len(retenus):
            contrib = self.contributions(X[retenus])
            out["variables"] = [
                " ; ".join(libelle(self.variables[j]) for j in np.argsort(-ligne)[:top] if ligne[j] > 0)
                or "aucune variable ne domine : score porté par la combinaison de plusieurs écarts faibles"
                for ligne in contrib
            ]
        else:
            out["variables"] = []
        out["_ordre"] = out["niveau"].map({nom: i for i, nom in enumerate(ordre)})
        return out.sort_values(["_ordre", "score"], ascending=[True, False]).drop(columns="_ordre").reset_index(drop=True)

    def explication(self, journees: pd.DataFrame, top: int = 3) -> pd.DataFrame:
        """Détail de l'explication de chaque journée : les `top` variables qui
        contribuent le plus au score, avec leur valeur et leur contribution."""
        colonnes = ["user", "date", "rang", "variable", "libelle", "valeur", "contribution"]
        if journees.empty:
            return pd.DataFrame(columns=colonnes)
        X = journees[self.variables].to_numpy(dtype=np.float32)
        contrib = self.contributions(X)
        lignes = []
        for i, (user, date) in enumerate(zip(journees["user"], journees["date"])):
            for rang, j in enumerate(j for j in np.argsort(-contrib[i])[:top] if contrib[i, j] > 0):
                lignes.append((user, date, rang + 1, self.variables[j], libelle(self.variables[j]),
                               float(X[i, j]), float(contrib[i, j])))
        return pd.DataFrame(lignes, columns=colonnes)

    # ------------------------------------------------------------------
    def enregistrer(self, dossier: Path = CHECKPOINT_DIR) -> Path:
        dossier = Path(dossier)
        dossier.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.modeles, dossier / "modeles.joblib")
        np.save(dossier / "reference_validation.npy", self.reference)
        meta = {
            "feature_set": self.feature_set, "seeds": list(self.seeds), "variables": self.variables,
            "params": self.params, "seuils": self.seuils,
            "niveaux": {nom: tfp for nom, tfp in NIVEAUX}, "controle": self.controle,
        }
        (dossier / "approche.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        return dossier

    @classmethod
    def charger(cls, dossier: Path = CHECKPOINT_DIR) -> "ApprocheUEBA":
        dossier = Path(dossier)
        if not (dossier / "approche.json").exists():
            raise FileNotFoundError(
                f"Aucune approche enregistrée dans {dossier}. Lancez : python -m experiments.entrainer_approche"
            )
        meta = json.loads((dossier / "approche.json").read_text(encoding="utf-8"))
        approche = cls(feature_set=meta["feature_set"], seeds=tuple(meta["seeds"]), variables=meta["variables"],
                       params=meta["params"], seuils=meta["seuils"], controle=meta.get("controle", {}))
        approche.modeles = joblib.load(dossier / "modeles.joblib")
        approche.reference = np.load(dossier / "reference_validation.npy")
        return approche
