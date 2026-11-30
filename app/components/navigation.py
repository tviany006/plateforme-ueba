"""
Composants de navigation et headers.
Breadcrumbs, sidebar customisée, en-têtes de page.
"""
from __future__ import annotations

from textwrap import dedent

import streamlit as st

from app.theme import (
    COLOR_PRIMARY,
    COLOR_TEXT_PRIMARY,
    FONT_SIZE_LG,
    FONT_WEIGHT_BOLD,
)

ICON_SVGS = {
    "home": '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 10.5 12 3l9 7.5v9a1.5 1.5 0 0 1-1.5 1.5h-15A1.5 1.5 0 0 1 3 19.5z"/><path d="M9 21v-6h6v6"/></svg>',
    "data": '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 4h16v16H4z"/><path d="M8 16v-5M12 16V7M16 16v-8"/></svg>',
    "features": '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3v18M3 12h18"/><circle cx="12" cy="12" r="8"/></svg>',
    "models": '<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="6" cy="6" r="2.5"/><circle cx="18" cy="6" r="2.5"/><circle cx="12" cy="18" r="2.5"/><path d="m8 7 8 0M7.5 8l3 7M16.5 8l-3 7"/></svg>',
    "trend": '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 19 10 12l4 3 6-8"/><path d="M15 7h5v5"/></svg>',
    "live": '<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="8"/><circle cx="12" cy="12" r="2"/><path d="M12 4v3M20 12h-3M12 20v-3M4 12h3"/></svg>',
    "explain": '<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="11" cy="11" r="7"/><path d="m16 16 5 5M11 8v6M8 11h6"/></svg>',
    "audit": '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 3h12v18H6z"/><path d="m9 12 2 2 4-5M9 7h6M9 17h6"/></svg>',
    "quality": '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 4h16v16H4z"/><path d="M8 8h8M8 12h5M8 16h3"/><path d="m16 15 2 2 3-4"/></svg>',
    "dashboard": '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="4" y="4" width="6" height="6"/><rect x="14" y="4" width="6" height="6"/><rect x="4" y="14" width="6" height="6"/><rect x="14" y="14" width="6" height="6"/></svg>',
}


def render_page_header(
    title: str,
    subtitle: str = "",
    icon: str = "dashboard",
) -> None:
    """Header élégant pour début de page."""
    col1, col2 = st.columns([0.1, 0.9])
    with col1:
        svg = ICON_SVGS.get(icon, ICON_SVGS["dashboard"])
        st.html(
            f'<div style="width:32px;height:32px;color:{COLOR_PRIMARY};'
            f'fill:none;stroke:currentColor;stroke-width:1.8;'
            f'stroke-linecap:round;stroke-linejoin:round">{svg}</div>'
        )
    with col2:
        st.html(
            dedent(
                f"""
            <div>
                <h1 style="
                    font-size: {FONT_SIZE_LG};
                    font-weight: {FONT_WEIGHT_BOLD};
                    color: {COLOR_TEXT_PRIMARY};
                    margin: 0;
                    padding-top: 4px;
                ">{title}</h1>
            </div>
            """
            ),
        )
        if subtitle:
            st.caption(subtitle)
