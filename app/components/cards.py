"""
Composants KPI redesignés — cartes élégantes avec gradients et animations.
Remplace les st.metric() basiques par des visuels sophistiqués.
"""
from __future__ import annotations

from textwrap import dedent

import streamlit as st

from app.theme import (
    COLOR_PRIMARY,
    COLOR_SUCCESS,
    COLOR_TEXT_SECONDARY,
    COLOR_WARNING,
    COLOR_ERROR,
    FONT_WEIGHT_BOLD,
    FONT_WEIGHT_MEDIUM,
    FONT_SIZE_SM,
    FONT_SIZE_BASE,
    FONT_SIZE_XXL,
    SPACING_LG,
    SPACING_MD,
    SPACING_SM,
    BORDER_RADIUS_LG,
    COLOR_BORDER,
    COLOR_BG_TERTIARY,
    SHADOW_MD,
)


def render_kpi_card(
    label: str,
    value: str,
    accent_color: str = COLOR_PRIMARY,
    help_text: str | None = None,
    delta: str | None = None,
    delta_color: str | None = None,
) -> None:
    """Carte KPI élégante avec gradient et valeur mise en avant."""
    html = f"""
    <div style="
        background: linear-gradient(135deg, rgba(55, 138, 221, 0.1) 0%, rgba(55, 138, 221, 0.05) 100%);
        border-radius: {BORDER_RADIUS_LG};
        border: 1px solid {COLOR_BORDER};
        padding: {SPACING_LG};
        box-shadow: {SHADOW_MD};
        transition: all 0.3s ease;
        cursor: default;
    ">
        <div style="
            font-size: {FONT_SIZE_SM};
            color: {COLOR_TEXT_SECONDARY};
            font-weight: {FONT_WEIGHT_MEDIUM};
            text-transform: uppercase;
            letter-spacing: 0.5px;
            margin-bottom: {SPACING_MD};
        ">{label}</div>

        <div style="
            font-size: {FONT_SIZE_XXL};
            font-weight: {FONT_WEIGHT_BOLD};
            color: {accent_color};
            line-height: 1;
            margin-bottom: {SPACING_SM};
        ">{value}</div>
    """

    if delta:
        delta_html = f'<div style="color: {delta_color or COLOR_SUCCESS}; font-size: {FONT_SIZE_BASE}; font-weight: {FONT_WEIGHT_MEDIUM};">{delta}</div>'
        html += delta_html

    html += "</div>"

    st.html(dedent(html))

    if help_text:
        st.caption(help_text)


def render_info_box(
    text: str,
    title: str = "",
    icon: str = "i",
    type_: str = "info",
) -> None:
    """Boîte d'information stylisée."""
    color_map = {
        "info": COLOR_PRIMARY,
        "success": COLOR_SUCCESS,
        "warning": COLOR_WARNING,
        "error": COLOR_ERROR,
    }
    color = color_map.get(type_, COLOR_PRIMARY)

    html = f"""
    <div style="
        border-left: 4px solid {color};
        background: {COLOR_BG_TERTIARY};
        padding: {SPACING_LG};
        border-radius: {BORDER_RADIUS_LG};
        margin: {SPACING_MD} 0;
    ">
        <div style="
            font-weight: {FONT_WEIGHT_BOLD};
            color: {color};
            margin-bottom: {SPACING_SM};
            display: flex;
            align-items: center;
            gap: {SPACING_SM};
        ">
            <span>{title if title else "Information"}</span>
        </div>
        <div style="color: {COLOR_TEXT_SECONDARY}; line-height: 1.5;">
            {text}
        </div>
    </div>
    """
    st.html(dedent(html))


def render_legacy_notice(scope: str) -> None:
    """Signale une section alimentée par les résultats de l'ancien protocole."""
    render_info_box(
        title="Ancien protocole",
        text=(
            f"{scope} provient de <code>results/legacy_avant_correction/</code> : "
            "trois modèles (Isolation Forest, K-means, autoencodeur LSTM), labels par "
            "intervalles d'<code>insiders.csv</code> et scores écrêtés. Ces résultats ne "
            "sont pas comparables au benchmark à 11 modèles et sont conservés pour "
            "traçabilité."
        ),
        type_="warning",
    )
