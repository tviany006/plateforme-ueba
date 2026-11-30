"""Formatage à la française et exports, partagés par toutes les pages.

- `fr` : nombre en texte avec virgule décimale et espace des milliers.
- `fr_table` : Styler pandas pour `st.dataframe` (virgule décimale, tri numérique
  conservé, car seul l'affichage change).
- `download_table` / `download_figure` : boutons d'export CSV et PNG.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st


def fr(value: float, decimals: int = 3, percent: bool = False) -> str:
    """0.857 → « 0,857 » ; percent=True : 0.2234 → « 22,3 % »."""
    if value is None or pd.isna(value):
        return "—"
    if percent:
        value *= 100
    text = f"{value:,.{decimals}f}".replace(",", " ").replace(".", ",")
    return f"{text} %" if percent else text


def fr_table(frame: pd.DataFrame, decimals: int = 3, percent: tuple[str, ...] = (), integers: tuple[str, ...] = ()):
    """Styler affichant les décimales à la française. Les colonnes `percent`
    sont multipliées par 100 à l'affichage ; `integers` sans décimale."""
    formats = {}
    for column in frame.columns:
        if column in percent:
            formats[column] = lambda v: fr(v, 1, percent=True)
        elif column in integers:
            formats[column] = lambda v: fr(v, 0)
        elif pd.api.types.is_float_dtype(frame[column]):
            formats[column] = lambda v, d=decimals: fr(v, d)
        elif pd.api.types.is_integer_dtype(frame[column]):
            formats[column] = lambda v: fr(v, 0)
    return frame.style.format(formats, na_rep="—")


def download_table(frame: pd.DataFrame, name: str, label: str = "Télécharger le tableau (CSV)") -> None:
    """CSV au format français (séparateur ; et virgule décimale), lisible par Excel."""
    st.download_button(
        label,
        frame.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"),
        file_name=f"{name}.csv",
        mime="text/csv",
        icon=":material/download:",
        key=f"download_{name}",
    )


def download_figure(path: Path, label: str | None = None) -> None:
    """Bouton d'export d'une figure du mémoire (PNG de `memoire/figures/`)."""
    if not path.exists():
        return
    st.download_button(
        label or f"Télécharger la figure ({path.name})",
        path.read_bytes(),
        file_name=path.name,
        mime="image/png",
        icon=":material/image:",
        key=f"figure_{path.stem}",
    )


def pluriel(n: int, singulier: str, pluriel_: str | None = None) -> str:
    """« 1 jour », « 2 jours » : accorde le nom au nombre (au lieu de « jour(s) »)."""
    return f"{n} {singulier if abs(int(n)) <= 1 else (pluriel_ or singulier + 's')}"
