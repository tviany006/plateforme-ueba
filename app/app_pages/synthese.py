"""Synthèse visuelle : diagrammes et graphiques de présentation (soutenance)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import altair as alt
import pandas as pd
import streamlit as st

from app.components.final_results import (
    FEATURE_SET_LABELS,
    MAIN_FEATURE_SET,
    final_model_composition,
    final_pr_curves,
    final_weights,
    model_display,
    final_scores,
    final_tradeoff,
    seed_stability,
    split_summary,
)
from app.components.formatting import download_figure, fr, fr_table
from app.components.navigation import render_page_header

FIGURES = Path(__file__).resolve().parents[2] / "memoire" / "figures"

render_page_header(
    "Synthèse visuelle",
    "Le mémoire en diagrammes et en graphiques : protocole, modèle final, comparaison et détection.",
    icon="dashboard",
)
st.caption(
    "Chaque graphique est aussi disponible en PNG haute résolution (bouton sous le graphique ou onglet "
    "« Galerie ») pour les diapositives et le mémoire. Figures générées par "
    "`python -m experiments.generate_presentation_figures`."
)

tab_protocol, tab_final, tab_compare, tab_detection, tab_gallery = st.tabs([
    ":material/account_tree: Protocole",
    ":material/hub: Modèle final",
    ":material/grid_on: Comparaison",
    ":material/timeline: Détection",
    ":material/photo_library: Galerie",
])

# --- Protocole -------------------------------------------------------------
with tab_protocol:
    st.subheader("Chaîne de traitement")
    st.graphviz_chart(
        """
        digraph {
          rankdir=LR; node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, color="#1F2937"];
          edge [color="#4B5563"];
          logs [label="Journaux CERT r4.2\\n5 sources · 16 Go\\n32,8 M d'événements", fillcolor="#DCE8F8"];
          table [label="Table jour-utilisateur\\n330 452 lignes\\n1 000 employés · 501 jours", fillcolor="#DCE8F8"];
          feats [label="Variables\\n12 de base + UEBA\\n(profil, pairs, contenu)", fillcolor="#D5F0E3"];
          split [label="Découpage chronologique\\n55 / 15 / 30\\nzone tampon de 14 jours", fillcolor="#FFF1D6"];
          models [label="4 modèles candidats\\nréglés par Optuna\\nsur la validation", fillcolor="#F3E1F7"];
          final [label="Score journalier\\nXGBoost, choisi\\nsur la validation", fillcolor="#D5F0E3"];
          risk [label="Risque par employé\\nmaximum sur\\n5 jours actifs", fillcolor="#D5F0E3"];
          eval [label="Évaluation sur le test\\nIC bootstrap · tests appariés\\ncorrection de Holm", fillcolor="#FDE0DC"];
          loop [label="Retour de l'analyste\\nréentraînement\\nchaque semaine", fillcolor="#FFF1D6"];
          logs -> table -> feats -> split -> models -> final -> risk -> eval;
          risk -> loop [style=dashed]; loop -> final [style=dashed];
        }
        """,
        width="stretch",
    )
    download_figure(FIGURES / "pres_chaine_traitement.png")

    st.subheader("Découpage chronologique sans fuite")
    split = split_summary()
    if not split.empty:
        labels = {"train": "Entraînement", "validation": "Validation", "test": "Test"}
        view = split.assign(
            periode=split["partition"].map(labels),
            debut=pd.to_datetime(split["start"]),
            fin=pd.to_datetime(split["end"]),
            texte=lambda f: f["positive_days"].astype(str) + " journées malv. · " + f["insiders"].astype(str) + " initiés",
        )
        buffers = view.sort_values("debut").iloc[1:].assign(
            fin=lambda f: f["debut"], debut=lambda f: f["debut"] - pd.Timedelta(days=14), periode="Zone tampon (14 j)", texte=""
        )
        bars = pd.concat([view, buffers], ignore_index=True)
        chart = alt.Chart(bars).mark_bar(height=46).encode(
            x=alt.X("debut:T", title=None, axis=alt.Axis(format="%m/%Y")), x2="fin:T",
            color=alt.Color("periode:N", title=None, scale=alt.Scale(
                domain=["Entraînement", "Zone tampon (14 j)", "Validation", "Test"],
                range=["#2a78d6", "#C9CED6", "#e9a23b", "#1E8449"])),
            tooltip=["periode", alt.Tooltip("debut:T", format="%d/%m/%Y"), alt.Tooltip("fin:T", format="%d/%m/%Y"), "texte"],
        )
        text = alt.Chart(view).mark_text(color="white", fontWeight="bold", fontSize=11).encode(
            x=alt.X("milieu:T"), text="texte:N"
        ).transform_calculate(milieu="(toDate(datum.debut) + toDate(datum.fin)) / 2")
        st.altair_chart((chart + text).properties(height=90), width="stretch")
        st.caption("Chaque incident appartient à la seule partition où il commence ; les 14 premiers jours de la "
                   "validation et du test sont retirés. Le test ne sert qu'au calcul final.")
    download_figure(FIGURES / "pres_protocole_decoupage.png")

    st.subheader("Les quatre modèles candidats")
    st.graphviz_chart(
        """
        digraph {
          rankdir=LR; node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=10, color="#1F2937"];
          root [label="4 candidats\\n3 paradigmes", fillcolor="#E5E7EB"];
          sup [label="Supervisés\\n(ensembles d'arbres)", fillcolor="#D6E6FB"];
          seq [label="Supervisé séquentiel", fillcolor="#D6E6FB"];
          uns [label="Non supervisé", fillcolor="#FDEBD0"];
          xgb [label="XGBoost (boosting)\\nretenu", fillcolor="#D5F0E3"];
          rf [label="Random Forest (bagging)", fillcolor="#FFFFFF"];
          lstm [label="LSTM\\n10 dernières journées", fillcolor="#FFFFFF"];
          iso [label="Isolation Forest\\nsans étiquette", fillcolor="#FFFFFF"];
          other [label="7 autres modèles\\nvérification complémentaire\\n(annexe du mémoire)", fillcolor="#F3F4F6", style="rounded,dashed"];
          root -> sup; root -> seq; root -> uns;
          sup -> xgb; sup -> rf; seq -> lstm; uns -> iso; root -> other [style=dashed];
        }
        """,
        width="stretch",
    )

# --- Modèle final ----------------------------------------------------------
with tab_final:
    st.subheader("Architecture du modèle final")
    weights = final_weights()
    weight_text = " · ".join(f"{n.upper() if n != 'xgboost' else 'XGBoost'} {fr(w, 1)}" for n, w in weights.items())
    st.graphviz_chart(
        """
        digraph {
          rankdir=LR; node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, color="#1F2937"];
          day [label="Journée de l'employé\\n63 variables UEBA", fillcolor="#DCE8F8"];
          win [label="Fenêtre des 10 derniers jours\\n10 × 63", fillcolor="#DCE8F8"];
          xgb [label="XGBoost\\nmoyenné sur 5 graines", fillcolor="#D6E6FB"];
          lstm [label="LSTM\\nmoyenné sur 5 graines", fillcolor="#FDE3D3"];
          gru [label="GRU\\nmoyenné sur 5 graines", fillcolor="#FDE3D3"];
          avg [label="Rangs pondérés\\npoids choisis sur la validation\\n%s", fillcolor="#D5F0E3"];
          thr [label="Seuil fixé sur la validation\\n(ex. 1 %% de faux positifs)", fillcolor="#FFF1D6"];
          alert [label="File d'alertes\\ndu SOC", fillcolor="#FDE0DC"];
          day -> xgb; win -> lstm; win -> gru; xgb -> avg; lstm -> avg; gru -> avg; avg -> thr -> alert;
        }
        """ % weight_text,
        width="stretch",
    )
    st.caption(
        "Le modèle est choisi parmi quatre candidats ; la combinaison pondérée de XGBoost et des réseaux récurrents, "
        f"testée sur la validation, retient : **{final_model_composition()}**. "
        "La moyenne XGBoost + LSTM, meilleure au test mais moins bonne en validation, n'est qu'une "
        "analyse a posteriori."
    )
    download_figure(FIGURES / "pres_modele_final.png")

    left, right = st.columns(2)
    with left:
        st.subheader("Courbes précision-rappel")
        curves = final_pr_curves()
        if not curves.empty:
            st.altair_chart(
                alt.Chart(curves).mark_line().encode(
                    x=alt.X("recall:Q", title="Rappel"), y=alt.Y("precision:Q", title="Précision", scale=alt.Scale(domain=[0, 1])),
                    color=alt.Color("score:N", title=None, scale=alt.Scale(
                        domain=list(curves["score"].unique()), range=["#1E8449", "#8E44AD", "#eb6834", "#2a78d6"])),
                    tooltip=["score", alt.Tooltip("recall:Q", format=".2f"), alt.Tooltip("precision:Q", format=".2f")],
                ).properties(height=340),
                width="stretch",
            )
            st.caption("Test, jeu `ueba_robust`. Plus la courbe est haute et à droite, mieux c'est ; le hasard vaut 0,003.")
        download_figure(FIGURES / "pres_courbes_pr.png")
    with right:
        st.subheader("Séparation des journées")
        scores = final_scores()
        if not scores.empty:
            hist = scores.assign(classe=scores["label"].map({0: "Normale", 1: "Malveillante"}))
            st.altair_chart(
                alt.Chart(hist).transform_bin("bin", "final", bin=alt.Bin(maxbins=50))
                .transform_aggregate(n="count()", groupby=["bin", "classe"])
                .transform_joinaggregate(total="sum(n)", groupby=["classe"])
                .transform_calculate(part="datum.n / datum.total")
                .mark_bar(opacity=0.7).encode(
                    x=alt.X("bin:Q", title="Score du modèle final (rang centile)"),
                    y=alt.Y("part:Q", title="Part des journées de la classe", scale=alt.Scale(type="symlog", constant=0.001)),
                    color=alt.Color("classe:N", title=None, scale=alt.Scale(domain=["Normale", "Malveillante"], range=["#2a78d6", "#d1495b"])),
                ).properties(height=340),
                width="stretch",
            )
            st.caption("Les journées malveillantes se concentrent tout en haut du classement.")
        download_figure(FIGURES / "pres_distribution_scores.png")

    st.subheader("Compromis charge du SOC / détection")
    trade = final_tradeoff()
    if not trade.empty:
        long = trade.melt(id_vars=["tfp_vise", "alertes_par_jour"], value_vars=["rappel", "precision"],
                          var_name="mesure", value_name="valeur")
        long["mesure"] = long["mesure"].map({"rappel": "Rappel (journées)", "precision": "Précision"})
        st.altair_chart(
            alt.Chart(long).mark_line(point=True).encode(
                x=alt.X("alertes_par_jour:Q", title="Alertes par jour (échelle log)", scale=alt.Scale(type="log")),
                y=alt.Y("valeur:Q", title=None, scale=alt.Scale(domain=[0, 1])),
                color=alt.Color("mesure:N", title=None, scale=alt.Scale(range=["#d1495b", "#1E8449"])),
                tooltip=[alt.Tooltip("tfp_vise:Q", format=".1%", title="TFP visé"),
                         alt.Tooltip("alertes_par_jour:Q", format=".1f"), "mesure", alt.Tooltip("valeur:Q", format=".3f")],
            ).properties(height=320),
            width="stretch",
        )
        best = trade.iloc[0]
        st.info(
            f"Au taux de faux positifs le plus bas testé ({fr(best['tfp_vise'], 1, percent=True)}), le modèle final ne "
            f"produit que {fr(best['alertes_par_jour'], 1)} alertes par jour, dont {fr(best['precision'], 0, percent=True)} "
            f"sont de vraies journées malveillantes, et détecte {int(best['inities_detectes'])} initiés sur "
            f"{int(best['inities_test'])}.",
            icon=":material/lightbulb:",
        )
        st.dataframe(
            fr_table(trade[["tfp_vise", "alertes_par_jour", "precision", "rappel", "inities_detectes", "tfp_reel"]],
                     percent=("tfp_vise", "tfp_reel")),
            column_config={"tfp_vise": "TFP visé (validation)", "alertes_par_jour": "Alertes / jour", "precision": "Précision",
                           "rappel": "Rappel", "inities_detectes": "Initiés détectés", "tfp_reel": "TFP réel (test)"},
            hide_index=True, width="stretch",
        )
    download_figure(FIGURES / "pres_compromis_alertes.png")

# --- Comparaison -------------------------------------------------------------
with tab_compare:
    st.subheader("Carte de chaleur : les onze modèles évalués × trois jeux")
    frames = []
    for fs in FEATURE_SET_LABELS:
        stab = seed_stability(fs)
        if not stab.empty:
            frames.append(stab[["model", "auc_pr_mean"]].assign(jeu=fs, model=stab["model"].map(model_display)))
    if frames:
        heat = pd.concat(frames, ignore_index=True)
        order = heat[heat["jeu"].eq(MAIN_FEATURE_SET)].sort_values("auc_pr_mean", ascending=False)["model"].tolist()
        base = alt.Chart(heat).encode(
            x=alt.X("jeu:N", title=None, sort=list(FEATURE_SET_LABELS)), y=alt.Y("model:N", title=None, sort=order)
        )
        st.altair_chart(
            (base.mark_rect().encode(color=alt.Color("auc_pr_mean:Q", title="AUC-PR", scale=alt.Scale(scheme="blues", domain=[0, 1])),
                                     tooltip=["model", "jeu", alt.Tooltip("auc_pr_mean:Q", format=".3f")])
             + base.mark_text(fontSize=11).encode(
                 text=alt.Text("auc_pr_mean:Q", format=".3f"),
                 color=alt.condition("datum.auc_pr_mean > 0.55", alt.value("white"), alt.value("#1F2937"))))
            .properties(height=420),
            width="stretch",
        )
        st.caption("AUC-PR moyenne sur 10 graines (test). `base_robust` et `ueba_robust` retirent l'artefact du volume web.")
    download_figure(FIGURES / "pres_heatmap_jeux_modeles.png")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Ablation UEBA**")
        if (FIGURES / "pres_ablation_ueba.png").exists():
            st.image(str(FIGURES / "pres_ablation_ueba.png"))
        download_figure(FIGURES / "pres_ablation_ueba.png")
    with c2:
        st.markdown("**Artefact du volume web**")
        if (FIGURES / "pres_volume_web.png").exists():
            st.image(str(FIGURES / "pres_volume_web.png"))
        download_figure(FIGURES / "pres_volume_web.png")

# --- Détection ---------------------------------------------------------------
with tab_detection:
    st.subheader("Frise de détection des initiés du test")
    scores = final_scores()
    if not scores.empty:
        fpr = st.segmented_control("Taux de faux positifs visé", options=[0.005, 0.01, 0.02],
                                   format_func=lambda v: fr(v, 1, percent=True), default=0.01, required=True, key="timeline_fpr")
        threshold = float(scores[f"threshold_fpr_{fpr:g}"].iloc[0])
        insiders = scores.loc[scores["label"].eq(1)].groupby("user")["date"].min().sort_values().index.tolist()
        rows = scores[scores["user"].isin(insiders)].assign(date=lambda f: pd.to_datetime(f["date"]))
        bad = rows[rows["label"].eq(1)].assign(type="Journée malveillante")
        alerts = rows[rows["final"] >= threshold].assign(type="Alerte")
        y = alt.Y("user:N", title=None, sort=insiders)
        layer = (
            alt.Chart(bad).mark_square(size=60, opacity=0.35, color="#d1495b").encode(
                x=alt.X("date:T", title=None), y=y, tooltip=["user", alt.Tooltip("date:T", format="%d/%m/%Y"), "type"])
            + alt.Chart(alerts).mark_tick(thickness=2, size=14, color="#1F2937").encode(
                x="date:T", y=y, tooltip=["user", alt.Tooltip("date:T", format="%d/%m/%Y"), alt.Tooltip("final:Q", format=".3f")])
        ).properties(height=28 * len(insiders) + 40)
        st.altair_chart(layer, width="stretch")
        st.caption(
            "Carrés rouges : journées malveillantes (vérité terrain CERT). Traits noirs : alertes du modèle final. "
            "Pour plusieurs initiés, des alertes apparaissent avant la première journée étiquetée malveillante : "
            "selon les labels ce sont des fausses alertes, mais elles peuvent aussi refléter des comportements "
            "préparatoires (par exemple la recherche d'emploi du scénario 2). C'est une piste de discussion, pas une preuve."
        )
    download_figure(FIGURES / "pres_frise_detection_inities.png")
    st.subheader("Robustesse dans le temps")
    if (FIGURES / "pres_walk_forward.png").exists():
        st.image(str(FIGURES / "pres_walk_forward.png"))
    download_figure(FIGURES / "pres_walk_forward.png")

# --- Galerie -----------------------------------------------------------------
with tab_gallery:
    st.caption("Toutes les figures de présentation, en PNG 200 dpi.")
    figures = sorted(FIGURES.glob("pres_*.png"))
    for start in range(0, len(figures), 2):
        cols = st.columns(2)
        for col, path in zip(cols, figures[start:start + 2]):
            with col, st.container(border=True):
                st.image(str(path))
                st.download_button(path.name, path.read_bytes(), file_name=path.name, mime="image/png",
                                   icon=":material/download:", key=f"gallery_{path.stem}", width="stretch")
