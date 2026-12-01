"""Jeux de variables du protocole (CLAUDE.md, décision n° 6).

Module léger (ni PyTorch ni modèles) : il est partagé par les scripts
d'expérience et par l'application Streamlit.
"""
from __future__ import annotations

from src.data.context_features import CONTEXT_FEATURE_NAMES
from src.data.features import FEATURE_NAMES
from src.data.ueba_features import (
    CONTENT_FEATURES,
    HOURS_FEATURES,
    content_profile_feature_names,
    peer_feature_names,
    profile_feature_names,
)

# Variables retirées du benchmark car redondantes sur CERT r4.2 :
# - n_file_to_removable_media : identique à n_file_events (chaque ligne de
#   file.csv est déjà une copie vers un support amovible) ;
# - n_events_total : combinaison linéaire exacte des autres compteurs ;
# - new_external_recipient_ratio : identique à new_recipient_ratio, le seul
#   domaine interne (dtaa.com) étant connu dès le premier jour.
REDUNDANT_FEATURES = frozenset(
    {"n_file_to_removable_media", "n_events_total", "new_external_recipient_ratio"}
)
FEATURE_SETS: dict[str, list[str]] = {
    "base": [f for f in FEATURE_NAMES if f not in REDUNDANT_FEATURES],
    "base_context": [
        f for f in (*FEATURE_NAMES, *CONTEXT_FEATURE_NAMES) if f not in REDUNDANT_FEATURES
    ],
}
# Ablation UEBA (HS2) : chaque jeu ajoute une famille au précédent.
FEATURE_SETS["ueba_profile"] = [
    *FEATURE_SETS["base"], *profile_feature_names(), *HOURS_FEATURES,
]
FEATURE_SETS["ueba_peers"] = [*FEATURE_SETS["ueba_profile"], *peer_feature_names()]
FEATURE_SETS["ueba_full"] = [
    *FEATURE_SETS["ueba_peers"], *CONTENT_FEATURES, *content_profile_feature_names(),
]
# Jeu « robuste » : sur CERT r4.2, le volume web journalier d'un utilisateur
# normal est quasi constant (il ne change que sur 0,45 % des journées normales,
# contre 71 % des journées malveillantes, où le générateur ajoute les visites de
# l'attaque). Le volume web et ses écarts au profil mesurent donc surtout un
# artefact du générateur synthétique ; ce jeu les retire pour estimer ce que
# les variables UEBA apportent sans lui. Les catégories de domaines restent.
HTTP_VOLUME_FEATURES = frozenset(
    {"n_http", "n_http_z30", "n_http_ratio_med", "n_http_peer_dev"}
)
FEATURE_SETS["base_robust"] = [
    f for f in FEATURE_SETS["base"] if f not in HTTP_VOLUME_FEATURES
]
FEATURE_SETS["ueba_robust"] = [
    f for f in FEATURE_SETS["ueba_full"] if f not in HTTP_VOLUME_FEATURES
]

# Ablation des familles UEBA sans volume web (même chaîne que l'ablation
# principale, chaque jeu ajoutant une famille au précédent) :
# base_robust -> ueba_profile_robust -> ueba_peers_robust -> ueba_robust.
FEATURE_SETS["ueba_profile_robust"] = [
    f for f in FEATURE_SETS["ueba_profile"] if f not in HTTP_VOLUME_FEATURES
]
FEATURE_SETS["ueba_peers_robust"] = [
    f for f in FEATURE_SETS["ueba_peers"] if f not in HTTP_VOLUME_FEATURES
]
