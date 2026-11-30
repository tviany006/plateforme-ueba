"""Variables comportementales : 12 variables de base, variables UEBA et fenêtres séquentielles."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import plotly.express as px
import streamlit as st

from app.components.cards import render_info_box, render_kpi_card
from app.components.formatting import download_table, fr
from app.components.navigation import render_page_header
from app.components.plots import _apply_theme
from app.theme import COLOR_ACCENT, COLOR_ERROR, COLOR_PRIMARY, COLOR_SECONDARY, COLOR_SUCCESS
from src.data.feature_sets import FEATURE_SETS, HTTP_VOLUME_FEATURES, REDUNDANT_FEATURES
from src.config import WINDOW_SIZE
from src.data.context_features import CONTEXT_FEATURE_NAMES
from app.components.final_results import daily_features
from src.data.loader import answers_available, list_users
from src.data.ueba_features import (
    CONTENT_FEATURES,
    HOURS_FEATURES,
    PROFILE_MIN_DAYS,
    PROFILE_WINDOW,
    content_profile_feature_names,
    peer_feature_names,
    profile_feature_names,
)

render_page_header(
    "Variables comportementales",
    "De la journée de travail brute aux variables UEBA : écart au profil personnel, aux pairs et contenu des activités.",
    icon="features",
)

BASE_FEATURES = FEATURE_SETS["base"]
MAIN_FEATURES = FEATURE_SETS["ueba_robust"]
FEATURE_DESCRIPTIONS = {
    "n_logon": "Nombre de connexions au cours de la journée",
    "n_logoff": "Nombre de déconnexions au cours de la journée",
    "n_pcs_used": "Nombre de postes distincts utilisés dans la journée",
    "ratio_off_hours_logon": "Proportion de connexions en dehors des heures de bureau (0 h-8 h, 18 h-24 h)",
    "n_device_connect": "Nombre de branchements de périphériques amovibles (clé USB, disque)",
    "n_device_disconnect": "Nombre de débranchements de périphériques amovibles",
    "n_http": "Nombre total de pages web visitées (variable de volume web, voir l'artefact)",
    "n_http_distinct_domains": "Nombre de domaines web distincts visités",
    "n_email": "Nombre de courriels envoyés",
    "total_email_size": "Volume total des courriels expédiés (octets)",
    "n_attachments": "Nombre de pièces jointes envoyées",
    "n_file_events": "Nombre de copies de fichiers vers un support amovible",
}
REDUNDANT_REASONS = {
    "n_file_to_removable_media": "identique à `n_file_events` (chaque ligne de file.csv est déjà une copie vers un support amovible)",
    "n_events_total": "combinaison linéaire exacte des autres compteurs",
    "new_external_recipient_ratio": "identique à `new_recipient_ratio` (un seul domaine interne)",
}
CONTENT_DESCRIPTIONS = {
    "n_http_job_search": "Visites de sites de recherche d'emploi",
    "n_http_file_sharing": "Visites de sites de partage de fichiers en ligne",
    "n_http_leak": "Visites de sites de divulgation (ex. wikileaks.org)",
    "n_email_external": "Courriels envoyés hors du domaine de l'entreprise",
    "n_email_external_attachments": "Pièces jointes envoyées hors de l'entreprise",
    "n_file_executable": "Copies de fichiers exécutables",
    "n_file_archive": "Copies d'archives (zip, rar…)",
}
HOURS_DESCRIPTIONS = {
    "first_logon_hour": "Heure de la première connexion",
    "last_activity_hour": "Heure de la dernière activité",
    "early_start_hours": "Avance de la première connexion sur l'heure médiane habituelle (heures, 0 si plus tard)",
    "late_end_hours": "Dépassement de la dernière activité sur l'heure médiane habituelle (heures, 0 si plus tôt)",
    "n_device_outside_personal_hours": "Branchements USB en dehors des horaires habituels de l'utilisateur",
}


feats = daily_features()
if feats.empty:
    st.warning("Table jour-utilisateur absente : lancez `python -m experiments.run_all --only integrity`.")
    st.stop()
labels_available = answers_available()

with st.container(border=True):
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Variables de base", str(len(BASE_FEATURES)), COLOR_PRIMARY, help_text="Jeu `base`")
    with k2:
        render_kpi_card("Variables du jeu principal", str(len(MAIN_FEATURES)), COLOR_SECONDARY,
                        help_text="Jeu `ueba_robust` : UEBA sans volume web")
    with k3:
        render_kpi_card("Fenêtre LSTM / GRU", f"{WINDOW_SIZE} jours", COLOR_ACCENT)
    with k4:
        render_kpi_card("Journées-utilisateur", fr(len(feats), 0), COLOR_SUCCESS)

tab_base, tab_ueba, tab_sets, tab_windows, tab_user = st.tabs([
    f":material/table_rows: Variables de base ({len(BASE_FEATURES)})",
    ":material/person_search: Variables UEBA",
    ":material/stacks: Jeux de variables",
    ":material/view_week: Fenêtres séquentielles",
    ":material/person: Par utilisateur",
])

with tab_base:
    st.subheader(f"Les {len(BASE_FEATURES)} variables de base")
    st.caption("Compteurs calculés pour chaque utilisateur et chaque jour, à partir des cinq journaux CERT.")
    desc = pd.DataFrame({"Variable": BASE_FEATURES, "Description": [FEATURE_DESCRIPTIONS.get(f, "—") for f in BASE_FEATURES]})
    st.dataframe(desc, width="stretch", hide_index=True)
    with st.expander("Variables retirées car redondantes"):
        for name in sorted(REDUNDANT_FEATURES):
            st.markdown(f"- `{name}` : {REDUNDANT_REASONS.get(name, 'redondante')}")

    st.subheader("Distribution d'une variable")
    with st.container(border=True):
        col_select, col_opt = st.columns([2, 1])
        feature_choice = col_select.selectbox(
            "Variable", BASE_FEATURES, index=BASE_FEATURES.index("ratio_off_hours_logon"), key="feature_choice"
        )
        nbins = col_opt.slider("Nombre de barres", 20, 100, 40, 5, key="feature_bins")
        plot_df = feats[[feature_choice, "label"]].copy()
        plot_df["classe"] = (
            plot_df["label"].map({0: "Normale", 1: "Malveillante"}) if labels_available else "Observée"
        )
        fig = px.histogram(
            plot_df, x=feature_choice, color="classe", barmode="overlay", opacity=0.7, nbins=nbins,
            histnorm="probability", color_discrete_map={"Normale": COLOR_PRIMARY, "Malveillante": COLOR_ERROR,
                                                       "Observée": COLOR_PRIMARY},
        )
        fig.update_layout(height=360, bargap=0.04, yaxis_title="Part des journées de la classe")
        st.plotly_chart(_apply_theme(fig), width="stretch")
        st.caption("Distributions normalisées par classe : les journées malveillantes ne représentent que 0,3 % du total.")

    st.subheader("Corrélations entre variables de base")
    fig_corr = px.imshow(feats[BASE_FEATURES].corr(), color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                         labels={"color": "Corrélation"})
    fig_corr.update_layout(height=480, margin={"l": 80, "r": 20, "t": 30, "b": 80})
    st.plotly_chart(_apply_theme(fig_corr), width="stretch")

with tab_ueba:
    st.subheader("Le principe UEBA")
    render_info_box(
        title="Une action n'est suspecte que par rapport aux habitudes",
        text=(
            "Copier 20 fichiers sur une clé USB est banal pour un administrateur, inhabituel pour un comptable. "
            "Les variables UEBA comparent donc chaque journée à l'historique de l'employé lui-même et à celui de "
            "ses pairs (même rôle dans l'annuaire LDAP). Toutes les références sont calculées sur les jours "
            "<strong>strictement antérieurs</strong> au jour évalué : aucune information future n'est utilisée, "
            "et la présence ou l'absence dans l'annuaire (qui trahirait les départs) n'est jamais une variable."
        ),
        type_="info",
    )
    st.graphviz_chart(
        """
        digraph {
          rankdir=LR; node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=10, color="#1F2937"];
          today [label="Compteur du jour J
(ex. branchements USB)", fillcolor="#DCE8F8"];
          past [label="Historique de l'employé
jours < J uniquement", fillcolor="#FFF1D6"];
          peers [label="Pairs du même rôle LDAP
le même jour J", fillcolor="#FFF1D6"];
          z [label="Écart au profil
(z-score sur 30 jours)", fillcolor="#D5F0E3"];
          r [label="Rapport à la
médiane personnelle", fillcolor="#D5F0E3"];
          pd [label="Écart à la médiane
des pairs", fillcolor="#D5F0E3"];
          model [label="Modèles", fillcolor="#F3E1F7"];
          today -> z; past -> z; today -> r; past -> r; today -> pd; peers -> pd;
          z -> model; r -> model; pd -> model;
        }
        """,
        width="stretch",
    )
    families = pd.DataFrame([
        {"Famille": "Écart au profil personnel (z-score)", "Nombre": len([f for f in profile_feature_names() if f.endswith("_z30")]),
         "Calcul": f"(x − moyenne des {PROFILE_WINDOW} jours actifs précédents) / (écart-type + 1), après {PROFILE_MIN_DAYS} jours d'historique",
         "Exemple": "n_device_connect_z30"},
        {"Famille": "Rapport à la médiane personnelle", "Nombre": len([f for f in profile_feature_names() if f.endswith("_ratio_med")]),
         "Calcul": "x / (médiane de tout l'historique antérieur + 1)", "Exemple": "n_device_disconnect_ratio_med"},
        {"Famille": "Horaires personnels", "Nombre": len(HOURS_FEATURES),
         "Calcul": "Heures d'arrivée et de départ comparées aux habitudes de l'utilisateur", "Exemple": "late_end_hours"},
        {"Famille": "Écart aux pairs LDAP", "Nombre": len(peer_feature_names()),
         "Calcul": "(x − médiane du rôle le même jour) / (écart interquartile + 1)", "Exemple": "n_email_peer_dev"},
        {"Famille": "Contenu des activités", "Nombre": len(CONTENT_FEATURES),
         "Calcul": "Catégories de sites, courriels externes, types de fichiers", "Exemple": "n_http_job_search"},
        {"Famille": "Écart au profil du contenu", "Nombre": len(content_profile_feature_names()),
         "Calcul": "z-score des variables de contenu sur l'historique personnel", "Exemple": "n_http_job_search_z30"},
    ])
    st.dataframe(families, hide_index=True, width="stretch")
    left, right = st.columns(2)
    with left:
        st.markdown("**Variables de contenu**")
        st.dataframe(pd.DataFrame({"Variable": list(CONTENT_DESCRIPTIONS), "Description": list(CONTENT_DESCRIPTIONS.values())}),
                     hide_index=True, width="stretch")
    with right:
        st.markdown("**Horaires personnels**")
        st.dataframe(pd.DataFrame({"Variable": list(HOURS_DESCRIPTIONS), "Description": list(HOURS_DESCRIPTIONS.values())}),
                     hide_index=True, width="stretch")
    st.caption(
        "Les catégories de domaines suivent la littérature sur CERT (Le et Zincir-Heywood, 2021 ; Le et al., 2020). "
        "Définitions complètes : `src/data/ueba_features.py`."
    )

with tab_sets:
    st.subheader("Jeux de variables comparés")
    sets = pd.DataFrame([
        {"Jeu": "base", "Variables": len(FEATURE_SETS["base"]), "Contenu": "12 variables de base", "Rôle": "Référence comparable à la littérature"},
        {"Jeu": "base_robust", "Variables": len(FEATURE_SETS["base_robust"]), "Contenu": "base sans n_http", "Rôle": "Contrôle de l'artefact du volume web"},
        {"Jeu": "ueba_profile", "Variables": len(FEATURE_SETS["ueba_profile"]), "Contenu": "+ profil personnel et horaires", "Rôle": "Ablation"},
        {"Jeu": "ueba_peers", "Variables": len(FEATURE_SETS["ueba_peers"]), "Contenu": "+ groupes de pairs LDAP", "Rôle": "Ablation"},
        {"Jeu": "ueba_full", "Variables": len(FEATURE_SETS["ueba_full"]), "Contenu": "+ contenu des activités", "Rôle": "Ablation"},
        {"Jeu": "ueba_robust", "Variables": len(FEATURE_SETS["ueba_robust"]), "Contenu": "ueba_full sans volume web", "Rôle": "Résultat principal"},
    ])
    st.dataframe(sets, hide_index=True, width="stretch")
    st.markdown("Variables de volume web retirées dans les jeux `_robust` : " + ", ".join(f"`{f}`" for f in sorted(HTTP_VOLUME_FEATURES)) + ".")
    with st.expander(f"Liste complète des {len(MAIN_FEATURES)} variables du jeu principal"):
        st.dataframe(pd.DataFrame({"Variable": MAIN_FEATURES}), hide_index=True, width="stretch")
        download_table(pd.DataFrame({"variable": MAIN_FEATURES}), "variables_ueba_robust")
    with st.expander("Variables contextuelles (piste abandonnée)"):
        st.markdown(
            f"Un premier essai ajoutait {len(CONTEXT_FEATURE_NAMES)} variables de nouveauté (nouveau poste, nouveau "
            "domaine, nouveau destinataire…) au jeu `base` (`base_context`). Elles n'apportaient pas de gain et ont "
            "été remplacées par les variables UEBA, plus riches."
        )

with tab_windows:
    st.subheader("Fenêtres glissantes des modèles séquentiels")
    render_info_box(
        title="Principe",
        text=(
            f"Le LSTM (et le GRU de l'annexe) reçoivent les {WINDOW_SIZE} derniers jours de l'utilisateur (jusqu'au jour évalué inclus) "
            "et prédisent l'étiquette de ce dernier jour. Ils peuvent ainsi relier des actions préparatoires étalées "
            "dans le temps (recherche d'emploi, puis copies USB) au geste final. Les fenêtres sont construites sur "
            "l'historique complet puis réparties selon leur dernier jour, ce qui respecte la zone tampon."
        ),
        type_="info",
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        render_kpi_card("Taille de fenêtre", f"{WINDOW_SIZE} jours", COLOR_PRIMARY,
                        help_text="5 et 20 jours testés sur la validation (page Réglage et ablation)")
    with c2:
        render_kpi_card("Variables par jour", str(len(MAIN_FEATURES)), COLOR_SECONDARY, help_text="Jeu `ueba_robust`")
    with c3:
        render_kpi_card("Format d'entrée", f"(N, {WINDOW_SIZE}, {len(MAIN_FEATURES)})", COLOR_ACCENT)

with tab_user:
    st.subheader("Variables de base d'un utilisateur")
    users = list_users()
    if users:
        selected_user = st.selectbox("Utilisateur", users, key="feature_user")
        user_feats = feats[feats["user"] == selected_user].sort_values("date")
        st.dataframe(user_feats[["date", "label", *BASE_FEATURES]].tail(20), width="stretch", hide_index=True)
        st.caption("20 derniers jours observés pour cet utilisateur.")
    else:
        st.info("Aucun utilisateur disponible.")
