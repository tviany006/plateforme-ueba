"""Wrappers Plotly partagés entre les pages, pour garder un style cohérent
sans dupliquer la configuration des graphiques."""
from __future__ import annotations

import plotly.graph_objects as go

from app.theme import (
    COLOR_BG_DARK,
    COLOR_BG_SECONDARY,
    COLOR_TEXT_PRIMARY,
    COLOR_TEXT_SECONDARY,
    COLOR_BORDER,
    COLOR_PRIMARY,
    COLOR_SECONDARY,
    COLOR_ACCENT,
    COLOR_SUCCESS,
    COLOR_ERROR,
    FONT_FAMILY,
)


def _apply_theme(fig: go.Figure) -> go.Figure:
    """Applique le thème centralisé à un graphique Plotly."""
    fig.update_layout(
        plot_bgcolor=COLOR_BG_SECONDARY,
        paper_bgcolor=COLOR_BG_DARK,
        font={"family": FONT_FAMILY, "size": 12, "color": COLOR_TEXT_SECONDARY},
        xaxis={"showgrid": True, "gridwidth": 1, "gridcolor": COLOR_BORDER},
        yaxis={"showgrid": True, "gridwidth": 1, "gridcolor": COLOR_BORDER},
        hovermode="x unified",
        separators=", ",
        margin={"l": 50, "r": 20, "t": 40, "b": 50},
    )
    return fig


def sankey_data_flow() -> go.Figure:
    """Schéma de la chaîne de traitement : journaux CERT → variables → modèle
    final (XGBoost seul) → triage. Les épaisseurs sont indicatives, pas des volumes."""
    labels = [
        "HTTP (14,5 Go)", "Email (1,36 Go)", "Fichiers (193 Mo)", "Logon (58 Mo)", "Device (29 Mo)",  # 0-4
        "12 variables de base", "Variables UEBA (profil, pairs, contenu)",                         # 5-6
        "Modèle final : XGBoost seul",                                                              # 7
        "Alertes à examiner", "Journées non alertées",                                              # 8-9
    ]
    source = [0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 5, 6, 7, 7]
    target = [5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 7, 7, 8, 9]
    value = [4, 3, 2, 2, 2, 4, 3, 2, 2, 2, 13, 13, 4, 22]
    colors = [COLOR_PRIMARY] * 5 + [COLOR_SECONDARY, COLOR_ACCENT, COLOR_SUCCESS, COLOR_ERROR, COLOR_BORDER]
    fig = go.Figure(
        data=[
            go.Sankey(
                node=dict(pad=15, thickness=18, line=dict(color=COLOR_BORDER, width=0.5), label=labels, color=colors),
                link=dict(source=source, target=target, value=value, color="rgba(100, 149, 237, 0.25)"),
            )
        ]
    )
    fig.update_layout(
        font=dict(family=FONT_FAMILY, size=11, color=COLOR_TEXT_PRIMARY),
        paper_bgcolor="rgba(0,0,0,0)",
        height=320,
        margin={"l": 10, "r": 10, "t": 20, "b": 20},
    )
    return fig
