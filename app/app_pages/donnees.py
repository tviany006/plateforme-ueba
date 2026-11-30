from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.components.cards import render_info_box, render_kpi_card
from app.components.formatting import fr, pluriel
from app.components.navigation import render_page_header
from app.components.plots import _apply_theme
from app.theme import (
    COLOR_ACCENT,
    COLOR_ERROR,
    COLOR_PRIMARY,
    COLOR_SECONDARY,
    COLOR_SUCCESS,
    COLOR_WARNING,
)
from src.config import RESULTS_DIR
from app.components.final_results import daily_features
from src.data.loader import answers_available, load_psychometric, list_users
from src.scenarios.injection import scenario_table

render_page_header(
    "Données — CERT r4.2",
    "Volumétrie, activité temporelle et déséquilibre des classes",
    icon="data",
)


@st.cache_data
def _psychometric():
    return load_psychometric()


# La page lit la table jour-utilisateur en cache : elle ne recharge pas les
# journaux bruts (16 Go) et n'écrit jamais dans results/.
logs = None
feats = daily_features()
if feats.empty:
    st.warning("Table jour-utilisateur absente : lancez `python -m experiments.run_all --only integrity`.")
    st.stop()
psychometric = _psychometric()



if logs is None:
    render_info_box(
        title="Lecture des journaux volumineux",
        text=(
            "Les journaux CERT sont agrégés par morceaux. La page utilise les "
            "variables agrégées et ne charge pas les fichiers CSV complets en mémoire."
        ),
        type_="info",
    )

labels_available = answers_available()
if not labels_available:
    render_info_box(
        title="Étiquettes de référence absentes",
        text=(
            "Le jeu de données est exploité en détection non supervisée. Les alertes "
            "représentent des comportements atypiques et non des attaques confirmées. "
            "Les métriques supervisées et les scénarios de référence seront activés "
            "après l'intégration de l'archive CERT answers."
        ),
        type_="warning",
    )

status_cols = st.columns(3)
with status_cols[0]:
    render_kpi_card("Étiquettes officielles", "Disponibles" if labels_available else "Absentes", COLOR_SUCCESS if labels_available else COLOR_WARNING)
with status_cols[1]:
    render_kpi_card("Psychométrie", f"{len(psychometric):,} profils".replace(",", " "), COLOR_PRIMARY)
with status_cols[2]:
    render_kpi_card("Mode d'analyse", "Supervisé" if labels_available else "Non supervisé", COLOR_PRIMARY)

if psychometric.empty:
    st.info("Aucun fichier psychometric.csv détecté : les profils comportementaux restent disponibles sans métadonnées Big Five.")
else:
    matched_users = set(feats["user"].astype(str)) & set(psychometric["user_id"].astype(str))
    st.caption(
        f"Le fichier psychometric.csv est lu comme simple métadonnée (non utilisée par les modèles) : "
        f"{fr(len(matched_users), 0)} utilisateurs correspondent aux variables agrégées."
    )

if logs is not None and "to_removable_media" not in logs["file"].columns:
    render_info_box(
        title="Schéma CERT — supports amovibles",
        text=(
            "Le schéma CERT chargé ne contient pas `to_removable_media`, car chaque "
            "ligne de `file.csv` représente déjà une copie vers un support amovible. "
            "La feature est donc calculée à partir du nombre d'événements fichiers."
        ),
        type_="info",
    )

st.subheader("Vue d'ensemble de la volumétrie")
source_counts = pd.DataFrame(
    {
        "Source": ["Logon", "Device", "HTTP", "Email", "File"],
        "Événements": (
            [
                len(logs["logon"]), len(logs["device"]), len(logs["http"]),
                len(logs["email"]), len(logs["file"]),
            ]
            if logs is not None
            else [
                int((feats["n_logon"] + feats["n_logoff"]).sum()),
                int((feats["n_device_connect"] + feats["n_device_disconnect"]).sum()),
                int(feats["n_http"].sum()),
                int(feats["n_email"].sum()),
                int(feats["n_file_events"].sum()),
            ]
        ),
    }
)

kpi_cols = st.columns(5)
for col, row in zip(kpi_cols, source_counts.itertuples(index=False)):
    with col:
        render_kpi_card(row.Source, f"{row.Événements:,}".replace(",", " "), COLOR_PRIMARY)

chart_left, chart_right = st.columns([1, 1.7])
with chart_left:
    donut = px.pie(
        source_counts,
        names="Source",
        values="Événements",
        hole=0.62,
        color="Source",
        color_discrete_sequence=[
            COLOR_PRIMARY, COLOR_SECONDARY, COLOR_ACCENT, COLOR_WARNING, COLOR_ERROR
        ],
    )
    donut.update_traces(
        textinfo="percent",
        hovertemplate="<b>%{label}</b><br>%{value:,} événements<extra></extra>",
    )
    donut.update_layout(
        height=330,
        legend={"orientation": "h", "y": -0.12},
        margin={"l": 10, "r": 10, "t": 10, "b": 55},
    )
    st.plotly_chart(_apply_theme(donut), width="stretch")

with chart_right:
    bars = px.bar(
        source_counts.sort_values("Événements"),
        x="Événements",
        y="Source",
        orientation="h",
        text="Événements",
        color="Événements",
        color_continuous_scale=["#C9DAF5", COLOR_PRIMARY],
        labels={"Événements": "Nombre d'événements", "Source": ""},
    )
    bars.update_traces(
        texttemplate="%{text:,}",
        textposition="outside",
        hovertemplate="<b>%{y}</b><br>%{x:,} événements<extra></extra>",
    )
    bars.update_layout(
        height=330,
        coloraxis_showscale=False,
        margin={"l": 20, "r": 60, "t": 10, "b": 50},
    )
    st.plotly_chart(_apply_theme(bars), width="stretch")

st.subheader("Déséquilibre des classes (ρ)" if labels_available else "Référence des labels")
if not labels_available:
    st.info(
        "La distribution des classes et le taux de menace sont masqués : "
        "aucune vérité terrain CERT n'est actuellement chargée."
    )
else:
    n_pos = int((feats["label"] == 1).sum())
    n_total = len(feats)
    rho = n_pos / n_total if n_total else 0
    left, right = st.columns([1, 2])
    with left:
        render_kpi_card(
            "ρ = malveillant / total",
            f"{fr(rho, 4)}",
            accent_color=COLOR_WARNING,
            help_text=f"{fr(n_pos, 0)} journées malveillantes sur {fr(n_total, 0)} au total",
        )
    with right:
        counts = feats["label"].value_counts().rename({0: "Normal", 1: "Malveillant"})
        class_fig = px.bar(
            x=counts.index,
            y=counts.values,
            color=counts.index,
            text=counts.values,
            color_discrete_map={"Normal": "#0072B2", "Malveillant": "#E69F00"},
            labels={"x": "", "y": "Journées-utilisateur"},
        )
        class_fig.update_traces(
            texttemplate="%{text:,}",
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>%{y:,} journées-utilisateur<extra></extra>",
        )
        class_fig.update_layout(showlegend=False, height=300, yaxis_type="log")
        st.plotly_chart(_apply_theme(class_fig), width="stretch")

    balance_path = RESULTS_DIR / "class_balance_by_split.parquet"
    by_user_path = RESULTS_DIR / "positive_days_by_user.parquet"
    if balance_path.exists() and by_user_path.exists():
        st.markdown("**Composition des positifs**")
        st.caption(
            "Le déséquilibre ne se limite pas au ratio global : les positifs viennent "
            "de quelques initiés et d'un scénario dominant. Généré par "
            "`python -m experiments.run_class_balance`."
        )
        balance = pd.read_parquet(balance_path)
        by_user = pd.read_parquet(by_user_path)
        scenario_colors = {"1": "#2a78d6", "2": "#eb6834", "3": "#1baf7a"}
        split_labels = {"train": "Entraînement", "validation": "Validation", "test": "Test"}

        totals = balance[balance["scenario"].eq("all")].copy()
        totals["Période"] = totals["split"].map(split_labels)
        totals = totals.rename(
            columns={
                "n_days": "Journées",
                "n_positive": "Positives",
                "prevalence": "Prévalence",
                "negatives_per_positive": "Négatifs / positif",
                "n_insiders": "Initiés",
            }
        )
        st.dataframe(
            totals[["Période", "Journées", "Positives", "Prévalence", "Négatifs / positif", "Initiés"]]
            .style.format({"Prévalence": lambda v: fr(v, 2, percent=True), "Négatifs / positif": lambda v: fr(v, 0), "Journées": lambda v: fr(v, 0)}),
            hide_index=True,
            width="stretch",
        )

        split_col, user_col = st.columns(2)
        with split_col:
            per_scenario = balance[balance["scenario"].ne("all")].copy()
            per_scenario["Période"] = per_scenario["split"].map(split_labels)
            per_scenario["Scénario"] = per_scenario["scenario"]
            split_fig = px.bar(
                per_scenario,
                y="Période",
                x="n_positive",
                color="Scénario",
                orientation="h",
                color_discrete_map=scenario_colors,
                category_orders={"Période": list(split_labels.values()), "Scénario": ["1", "2", "3"]},
                custom_data=["n_insiders"],
                labels={"n_positive": "Journées positives", "Période": ""},
            )
            split_fig.update_traces(
                marker_line_color="white",
                marker_line_width=2,
                hovertemplate="Scénario %{fullData.name}<br>%{x} journées positives"
                "<br>%{customdata[0]} initiés<extra></extra>",
            )
            split_fig.update_layout(height=300, legend_title_text="Scénario", title="Positifs par période")
            st.plotly_chart(_apply_theme(split_fig), width="stretch")
        with user_col:
            by_user = by_user.assign(Scénario=by_user["scenario"].astype(str), rang=range(1, len(by_user) + 1))
            user_fig = px.bar(
                by_user,
                x="rang",
                y="n_positive",
                color="Scénario",
                color_discrete_map=scenario_colors,
                category_orders={"Scénario": ["1", "2", "3"]},
                custom_data=["user"],
                labels={"rang": "Initiés triés", "n_positive": "Journées positives"},
            )
            user_fig.update_traces(
                hovertemplate="%{customdata[0]}<br>%{y} journées positives<extra></extra>"
            )
            user_fig.add_hline(
                y=by_user["n_positive"].median(),
                line_dash="dash",
                annotation_text=f"médiane = {fr(by_user['n_positive'].median(), 0)} jours",
            )
            user_fig.update_layout(height=300, bargap=0.15, title="Journées positives par initié")
            st.plotly_chart(_apply_theme(user_fig), width="stretch")

        test_scenarios = balance[balance["split"].eq("test") & balance["scenario"].ne("all")]
        rare = test_scenarios[test_scenarios["n_positive"] < 10]
        if not rare.empty:
            st.warning(
                "Au test, "
                + ", ".join(
                    f"le scénario {row.scenario} ne compte que {pluriel(row.n_positive, 'journée positive', 'journées positives')} "
                    f"({pluriel(row.n_insiders, 'initié')})"
                    for row in rare.itertuples()
                )
                + " : ses métriques ne sont pas interprétables."
            )

st.subheader("Activité comportementale dans le temps")
if labels_available:
    daily = feats.groupby(["date", "label"])["n_events_total"].sum().reset_index()
    daily["Type"] = daily["label"].map({0: "Normal", 1: "Malveillant"})
else:
    daily = feats.groupby("date", as_index=False)["n_events_total"].sum()
    daily["Type"] = "Activité observée"
activity = px.area(
    daily,
    x="date",
    y="n_events_total",
    color="Type",
    color_discrete_map={"Normal": "#0072B2", "Malveillant": "#E69F00", "Activité observée": "#0072B2"},
    labels={"n_events_total": "Événements", "date": "Date", "Type": ""},
)
activity.update_traces(
    mode="lines",
    hovertemplate="<b>%{x|%d/%m/%Y}</b><br>%{fullData.name}: %{y:,}<extra></extra>",
)
activity.update_layout(height=360, legend={"orientation": "h", "y": 1.08, "x": 0})
st.plotly_chart(_apply_theme(activity), width="stretch")

st.info(
    "Les alertes du modèle final sont présentées dans la **Console d'audit SOC** et le rejeu par utilisateur dans "
    "**Scoring au fil de l'eau**.",
    icon=":material/info:",
)

trend_left, trend_right = st.columns(2)
with trend_left:
    rolling = (
        feats.groupby("date")["n_events_total"]
        .sum()
        .sort_index()
        .rolling(7, min_periods=1)
        .mean()
        .rename("Moyenne mobile")
        .reset_index()
    )
    rolling_fig = px.line(
        rolling,
        x="date",
        y="Moyenne mobile",
        labels={"date": "Date", "Moyenne mobile": "Événements moyens"},
    )
    rolling_fig.update_traces(
        line={"color": COLOR_SECONDARY, "width": 3},
        hovertemplate="<b>%{x|%d/%m/%Y}</b><br>Moyenne: %{y:.0f}<extra></extra>",
    )
    rolling_fig.update_layout(height=260)
    st.caption("Tendance — moyenne mobile sur 7 jours")
    st.plotly_chart(_apply_theme(rolling_fig), width="stretch")

with trend_right:
    weekday = (
        feats.assign(day=feats["date"].dt.day_name())
        .groupby("day")["n_events_total"]
        .mean()
        .reindex(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
        .dropna()
        .rename(index={
            "Monday": "Lun", "Tuesday": "Mar", "Wednesday": "Mer",
            "Thursday": "Jeu", "Friday": "Ven", "Saturday": "Sam", "Sunday": "Dim",
        })
        .rename("Moyenne")
        .rename_axis("Jour")
        .reset_index()
    )
    weekday_fig = px.bar(
        weekday,
        x="Jour",
        y="Moyenne",
        color="Moyenne",
        color_continuous_scale=["#CDEBE7", COLOR_SECONDARY],
        labels={"Moyenne": "Événements moyens"},
    )
    weekday_fig.update_layout(
        height=260,
        coloraxis_showscale=False,
        margin={"l": 40, "r": 10, "t": 20, "b": 40},
    )
    st.caption("Rythme — volume moyen par jour de la semaine")
    st.plotly_chart(_apply_theme(weekday_fig), width="stretch")

st.subheader("Scénarios de menace connus")
if not labels_available:
    st.info(
        "Les étiquettes CERT sont absentes : aucun scénario de référence n'est affiché. "
        "Les alertes non supervisées restent exploratoires."
    )
else:
    st.dataframe(scenario_table(), width="stretch", hide_index=True)
    render_info_box(
        title="À propos des scénarios",
        text=(
            "CERT r4.2 injecte trois scénarios : fuite de données vers l'extérieur après un changement "
            "d'habitudes (scénario 1), vol de données sur clé USB avant un départ chez un concurrent "
            "(scénario 2) et sabotage par un administrateur mécontent (scénario 3)."
        ),
        type_="info",
    )

st.subheader("Explorateur d'utilisateur")
available_users = (
    list_users()
    if logs is not None
    else sorted(feats["user"].astype(str).unique().tolist())
)
selected_user = st.selectbox("Sélectionnez un utilisateur", available_users, key="user_explorer")
if selected_user:
    u_feats = feats[feats["user"].astype(str) == str(selected_user)].sort_values("date")

    if not u_feats.empty:
        n_days = len(u_feats)
        avg_events = u_feats["n_events_total"].mean()
        off_hours_pct = u_feats["ratio_off_hours_logon"].mean() * 100
        usb_total = int(u_feats["n_file_to_removable_media"].sum())
        is_insider = bool(u_feats["label"].max() == 1) if "label" in u_feats.columns else False

        kpi_u1, kpi_u2, kpi_u3, kpi_u4 = st.columns(4)
        with kpi_u1:
            render_kpi_card("Jours observés", str(n_days), COLOR_PRIMARY)
        with kpi_u2:
            render_kpi_card("Événements / jour", f"{fr(avg_events, 0)}", COLOR_SECONDARY)
        with kpi_u3:
            render_kpi_card("Connexions hors horaires", f"{fr(off_hours_pct, 1)} %", COLOR_WARNING if off_hours_pct > 15 else COLOR_PRIMARY)
        with kpi_u4:
            render_kpi_card("Transferts USB", str(usb_total), COLOR_ERROR if usb_total > 50 else COLOR_SUCCESS, help_text="Copies vers support amovible")

        col_timeline, col_psych = st.columns([1.3, 1])

        with col_timeline:
            st.markdown("**Chronologie de l'activité quotidienne**")
            u_feats_plot = u_feats.copy()
            u_feats_plot["Statut"] = u_feats_plot["label"].map({0: "Normal", 1: "Attaque scénarisée"}) if "label" in u_feats_plot.columns else "Activité"
            fig_user_time = px.line(
                u_feats_plot,
                x="date",
                y="n_events_total",
                color="Statut",
                color_discrete_map={"Normal": "#0072B2", "Attaque scénarisée": "#E69F00", "Activité": "#0072B2"},
                labels={"date": "Date", "n_events_total": "Événements totaux"},
            )
            fig_user_time.update_layout(height=290, margin={"l": 20, "r": 20, "t": 20, "b": 30})
            st.plotly_chart(_apply_theme(fig_user_time), width="stretch")

        with col_psych:
            st.markdown("**Profil psychométrique Big Five (OCEAN)**")
            user_psy = psychometric[psychometric["user_id"].astype(str) == str(selected_user)]
            if not user_psy.empty:
                row_psy = user_psy.iloc[0]
                categories = ["Ouverture (O)", "Conscience (C)", "Extraversion (E)", "Agréabilité (A)", "Névrosisme (N)"]
                user_vals = [float(row_psy["O"]), float(row_psy["C"]), float(row_psy["E"]), float(row_psy["A"]), float(row_psy["N"])]
                mean_vals = [float(psychometric["O"].mean()), float(psychometric["C"].mean()), float(psychometric["E"].mean()), float(psychometric["A"].mean()), float(psychometric["N"].mean())]

                fig_psy = go.Figure()
                fig_psy.add_trace(
                    go.Scatterpolar(
                        r=user_vals,
                        theta=categories,
                        fill="toself",
                        name=str(selected_user),
                        line_color=COLOR_PRIMARY,
                        opacity=0.75,
                    )
                )
                fig_psy.add_trace(
                    go.Scatterpolar(
                        r=mean_vals,
                        theta=categories,
                        fill="toself",
                        name="Moyenne entreprise",
                        line_color=COLOR_SECONDARY,
                        opacity=0.35,
                    )
                )
                fig_psy.update_layout(
                    polar=dict(
                        radialaxis=dict(visible=True, range=[10, 50], gridcolor="#D9E1EC"),
                        angularaxis=dict(tickfont=dict(size=10)),
                    ),
                    paper_bgcolor="rgba(0,0,0,0)",
                    height=290,
                    margin={"l": 30, "r": 30, "t": 20, "b": 30},
                    legend=dict(orientation="h", y=-0.15, x=0.5, xanchor="center"),
                )
                st.plotly_chart(fig_psy, width="stretch")
            else:
                st.info("Profil psychométrique non renseigné pour cet identifiant.")

        st.markdown("**Dernières observations agrégées**")
        st.dataframe(
            u_feats[["date", "n_events_total", "n_logon", "ratio_off_hours_logon", "n_file_to_removable_media", "n_http", "n_email"]].tail(15),
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("Aucune donnée pour cet utilisateur.")
