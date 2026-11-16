"""Единый визуальный стиль графиков (matplotlib для отчётов/ноутбуков, plotly для веб-приложения).

Палитра — проверенная на различимость при дальтонизме (категориальные цвета в фиксированном порядке),
диверги́рующая пара синий↔красный для вклада признаков и статусные цвета для вердиктов."""

from __future__ import annotations

import matplotlib as mpl

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
POSITIVE = "#e34948"   # признак повышает цену
NEGATIVE = "#2a78d6"   # признак снижает цену
NEUTRAL = "#898781"

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

STATUS = {"good": "#0ca30c", "warning": "#fab219", "serious": "#ec835a", "critical": "#d03b3b", "neutral": "#898781"}


def use_matplotlib_style() -> None:
    mpl.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK_SECONDARY,
        "axes.titlecolor": INK,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "grid.linestyle": "-",
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK_SECONDARY,
        "ytick.labelcolor": INK_SECONDARY,
        "text.color": INK,
        "legend.frameon": False,
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.prop_cycle": mpl.cycler(color=SERIES),
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
    })


def plotly_layout(**overrides) -> dict:
    """Базовый layout для plotly: прозрачный фон (подстраивается под светлую/тёмную тему Streamlit),
    волосяная сетка, без лишних рамок."""
    layout = dict(
        margin=dict(l=10, r=10, t=60, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        colorway=SERIES,
        separators=", ",  # десятичная запятая, пробел между разрядами
        hoverlabel=dict(font_size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1),
        xaxis=dict(showgrid=False, zeroline=False, linecolor=AXIS),
        yaxis=dict(gridcolor="rgba(137,135,129,0.25)", gridwidth=0.5, zeroline=False),
    )
    layout.update(overrides)
    return layout
