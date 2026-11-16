"""Общие компоненты веб-приложения: кэшированные загрузчики, форматирование, графики."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from car_advisor import config, fmt, viz
from car_advisor.data import database as db
from car_advisor.ml.predict import VERDICTS, PricePredictor

STATUS_ICONS = {"good": ":material/check_circle:", "warning": ":material/trending_up:",
                "serious": ":material/block:", "critical": ":material/warning:", "neutral": ":material/balance:"}
ACTION_STYLE = {
    "BUY": ("good", ":material/check_circle:"),
    "NEGOTIATE": ("warning", ":material/handshake:"),
    "VERIFY": ("critical", ":material/warning:"),
    "AVOID": ("serious", ":material/block:"),
    "CONSIDER_ALTERNATIVES": ("neutral", ":material/alt_route:"),
}
STYLE_RU = {"Sedan": "Седан", "Universal": "Универсал", "Hatchback": "Хэтчбек", "Crossover": "Кроссовер",
            "SUV": "Внедорожник", "Minivan": "Минивэн", "Coupe": "Купе", "Microvan": "Микровэн", "Combi": "Комби",
            "Pickup": "Пикап", "Cabriolet": "Кабриолет", "Roadster": "Родстер"}
FUEL_RU = {"Diesel": "Дизель", "Petrol": "Бензин", "Metan/Propan": "Газ (метан/пропан)", "Hybrid": "Гибрид",
           "Plug-in Hybrid": "Подключаемый гибрид", "Electric": "Электро"}
TRANSMISSION_RU = {"Manual": "Механика", "Automatic": "Автомат"}


# ---------- загрузчики ----------

@st.cache_resource(show_spinner="Загрузка ML-модели…")
def predictor() -> PricePredictor:
    return PricePredictor()


@st.cache_data(ttl=15, show_spinner=False)
def _database_problem() -> str | None:
    return db.database_problem()


def database_ready() -> bool:
    """Проверка БД до открытия страниц: понятное сообщение вместо traceback, если базы нет."""
    problem = _database_problem()
    if problem:
        st.error(f"**База данных недоступна:** {problem}.\n\nПроверьте `DATABASE_URL` в `.env` или подготовьте "
                 "данные командой `make pipeline`, затем обновите страницу.", icon=":material/database:")
        return False
    return True


def model_ready() -> bool:
    if not config.MODEL_PATH.exists():
        st.error("Модель ещё не обучена. Выполните в терминале: `python -m car_advisor.pipeline`", icon=":material/error:")
        return False
    return True


@st.cache_data(ttl=300, show_spinner=False)
def listings() -> pd.DataFrame:
    df = db.read_table("listings")
    df["age"] = df["listing_year"] - df["year"]
    return df


@st.cache_data(ttl=600, show_spinner=False)
def raw_listings() -> pd.DataFrame:
    return db.read_table("listings_raw")


@st.cache_data(ttl=600, show_spinner=False)
def quality_report() -> dict[str, Any] | None:
    if not config.QUALITY_REPORT_JSON.exists():
        return None
    return json.loads(config.QUALITY_REPORT_JSON.read_text(encoding="utf-8"))


@st.cache_data(ttl=3600, show_spinner=False)
def eur_mdl_rate() -> dict[str, Any]:
    from car_advisor.integrations.bnm import convert_from_eur
    return convert_from_eur(1, "MDL")


# ---------- форматирование ----------

def mdl(amount_eur: float) -> str:
    rate = eur_mdl_rate()
    return f"≈ {fmt.num(amount_eur * rate['rate'])} MDL" if rate.get("available") else ""


def verdict_badge(verdict: str) -> None:
    meta = VERDICTS[verdict]
    color = {"good": "green", "warning": "orange", "serious": "red", "critical": "red", "neutral": "gray"}[meta["status"]]
    st.badge(meta["label"], icon=STATUS_ICONS[meta["status"]], color=color)


def action_badge(action: str, label: str) -> None:
    status, icon = ACTION_STYLE[action]
    color = {"good": "green", "warning": "orange", "serious": "red", "critical": "red", "neutral": "gray"}[status]
    st.badge(label, icon=icon, color=color)


def page_header(title: str, caption: str) -> None:
    st.title(title)
    st.caption(caption)


# ---------- графики ----------

def price_ruler(fair: float, range50: list[float], range90: list[float], asking: float | None) -> go.Figure:
    """Линейка цены: полоса 90% (светлая), 50% (темнее), справедливая оценка и цена продавца."""
    lo = min(range90[0], asking or range90[0]) * 0.9
    hi = max(range90[1], asking or range90[1]) * 1.05
    fig = go.Figure()
    fig.add_shape(type="rect", x0=range90[0], x1=range90[1], y0=0.25, y1=0.75, line_width=0,
                  fillcolor="rgba(42,120,214,0.18)")
    fig.add_shape(type="rect", x0=range50[0], x1=range50[1], y0=0.25, y1=0.75, line_width=0,
                  fillcolor="rgba(42,120,214,0.40)")
    fig.add_trace(go.Scatter(x=[fair], y=[0.5], mode="markers+text", marker=dict(symbol="line-ns", size=34,
                  line=dict(width=3, color=viz.SERIES[0])), text=[f"оценка {fmt.eur(fair)}"],
                  textposition="top center", hovertemplate="Справедливая цена: %{x:,.0f} €<extra></extra>",
                  showlegend=False))
    if asking is not None:
        fig.add_trace(go.Scatter(x=[asking], y=[0.5], mode="markers+text", marker=dict(symbol="diamond", size=14,
                      color=viz.SERIES[1], line=dict(width=2, color="white")), text=[f"продавец {fmt.eur(asking)}"],
                      textposition="bottom center", hovertemplate="Цена продавца: %{x:,.0f} €<extra></extra>",
                      showlegend=False))
    for x, label in [(range90[0], "90%"), (range50[0], "50%")]:
        fig.add_annotation(x=x, y=0.78, text=label, showarrow=False, font=dict(size=11, color=viz.MUTED), xanchor="left")
    fig.update_layout(**viz.plotly_layout(height=150, margin=dict(l=10, r=10, t=10, b=30)))
    fig.update_xaxes(range=[lo, hi], ticksuffix=" €", tickformat=",.0f", showgrid=False)
    fig.update_yaxes(visible=False, range=[0, 1])
    return fig


def shap_waterfall(explanation: dict[str, Any], prediction: float) -> go.Figure:
    """Водопад: от базовой цены типичного авто к оценке — вклад каждого признака в евро."""
    factors = explanation["factors"]
    labels = ["Типичный авто"] + [f"{f['label']}<br><sup>{f['value']}</sup>" if f["value"] else f["label"]
                                   for f in factors] + ["Оценка"]
    values = [explanation["base_price_eur"]] + [f["effect_eur"] for f in factors] + [prediction]
    measures = ["absolute"] + ["relative"] * len(factors) + ["total"]
    text = [fmt.eur(values[0])] + [f"{'+' if f['effect_eur'] >= 0 else '−'}{fmt.eur(abs(f['effect_eur']))}"
                                     for f in factors] + [fmt.eur(prediction)]
    fig = go.Figure(go.Waterfall(
        x=labels, y=values, measure=measures, text=text, textposition="outside",
        increasing=dict(marker=dict(color=viz.POSITIVE)), decreasing=dict(marker=dict(color=viz.NEGATIVE)),
        totals=dict(marker=dict(color=viz.NEUTRAL)), connector=dict(line=dict(color=viz.AXIS, width=1)),
        hovertemplate="%{x}<br>%{text}<extra></extra>",
    ))
    fig.update_layout(**viz.plotly_layout(height=380, showlegend=False, margin=dict(l=10, r=10, t=30, b=10)))
    fig.update_yaxes(ticksuffix=" €", tickformat=",.0f", rangemode="tozero")
    return fig


def show_valuation(result: dict[str, Any]) -> None:
    """Блок результата оценки: цена, интервалы, вердикт, линейка и SHAP-объяснение."""
    fair = result["fair_price_eur"]
    cols = st.columns(3)
    cols[0].metric("Справедливая цена", fmt.eur(fair), help="Оценка ML-модели (LightGBM)")
    cols[0].caption(mdl(fair))
    cols[1].metric("Типичный диапазон (50%)", f"{fmt.num(result['range50_eur'][0])}–{fmt.eur(result['range50_eur'][1])}",
                   help="Половина похожих автомобилей продаётся в этом диапазоне")
    cols[2].metric("Широкий диапазон (90%)", f"{fmt.num(result['range90_eur'][0])}–{fmt.eur(result['range90_eur'][1])}",
                   help="90% похожих автомобилей продаётся в этом диапазоне")
    if result.get("verdict"):
        verdict_badge(result["verdict"])
        st.markdown(f"Цена продавца **{fmt.eur(result['asking_price_eur'])}** — это **{-result['deal_pct']:+.0%}** "
                    f"к справедливой оценке. {result['verdict_hint']}")
    st.plotly_chart(price_ruler(fair, result["range50_eur"], result["range90_eur"], result.get("asking_price_eur")),
                    width="stretch", config={"displayModeBar": False})
    for warning in result.get("warnings", []):
        st.warning(warning, icon=":material/info:")

    exp = result.get("explanation")
    if exp:
        st.subheader("Почему такая цена (SHAP)")
        st.caption(f"Отправная точка — типичный автомобиль на рынке ({fmt.eur(exp['base_price_eur'])}). "
                   "Каждый признак сдвигает оценку вверх (красный) или вниз (синий).")
        st.plotly_chart(shap_waterfall(exp, fair), width="stretch", config={"displayModeBar": False})
        with st.expander("Объяснение текстом", expanded=True):
            for line in exp["text"]:
                st.markdown(f"- {line}")
