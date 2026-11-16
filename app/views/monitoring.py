import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import ui

from car_advisor import fmt, viz
from car_advisor.monitoring.drift import LABELS, NUMERIC, drift_report, load_current, load_reference

ui.page_header("Мониторинг дрейфа данных", "Сравнение новых данных с обучающими: PSI, статистические тесты и "
               "качество модели — сигнал, когда пора переобучать")
if not ui.model_ready():
    st.stop()

DATASETS = {
    "holdout": "Новые объявления (отложенные, реальные)",
    "scenario": "Сценарий «рынок 2026» (синтетический)",
    "log": "Журнал оценок из приложения/API/агента",
}
dataset = st.segmented_control("Данные для проверки", list(DATASETS), default="holdout", format_func=DATASETS.get,
                               required=True)
if dataset == "scenario":
    st.caption("Синтетический сценарий для демонстрации: объявления на 5 лет новее, цены +25%, треть дизелей заменена "
               "гибридами и электромобилями, больше автоматов. Реальных открытых данных 2026 года нет.")


@st.cache_data(ttl=120, show_spinner="Считаю дрейф…")
def compute(name: str):
    reference, current = load_reference(), load_current(name)
    return reference, current, drift_report(reference, current, ui.predictor())


reference, current, report = compute(dataset)
status_box = {"stable": st.success, "watch": st.warning, "retrain": st.error, "insufficient": st.info}[report["status"]]
status_box(report["recommendation"], icon={"stable": ":material/check_circle:", "watch": ":material/visibility:",
                                           "retrain": ":material/autorenew:", "insufficient": ":material/hourglass_empty:"}[report["status"]])
if not report["features"]:
    st.stop()

k = st.columns(4)
k[0].metric("Эталон (обучение)", fmt.num(report["n_reference"]), border=True)
k[1].metric("Новые данные", fmt.num(report["n_current"]), border=True)
perf = report.get("performance")
if perf:
    k[2].metric("MAPE на новых данных", f"{perf['mape']:.1%}", f"{perf['mape_change']:+.0%} к обучению",
                delta_color="inverse", border=True)
    k[3].metric("Смещение оценок", f"{perf['median_bias']:+.0%}", help="Медиана (оценка − цена) / цена: отрицательное "
                "значение — модель систематически занижает цены", border=True)

features = pd.DataFrame(report["features"])
status_ru = {"stable": "стабильно", "moderate": "умеренный сдвиг", "drift": "дрейф"}
type_ru = {"numeric": "числовой", "categorical": "категориальный"}
st.dataframe(features.assign(status=features["status"].map(status_ru), type=features["type"].map(type_ru))[
                 ["label", "type", "psi", "test", "p_value", "status"]],
             hide_index=True, column_config={
                 "label": "Признак", "type": "Тип", "psi": st.column_config.NumberColumn("PSI", format="%.3f"),
                 "test": "Тест", "p_value": st.column_config.NumberColumn("p-value", format="%.2e"), "status": "Статус"})
st.caption("PSI < 0.1 — стабильно, 0.1–0.25 — умеренный сдвиг, > 0.25 — дрейф. На больших выборках тесты находят "
           "статистически значимые, но практически несущественные различия, поэтому решение принимается по PSI и "
           "качеству модели.")

feature = st.selectbox("Распределение признака", features["feature"], format_func=LABELS.get)
fig = go.Figure()
if feature in NUMERIC:
    lo, hi = np.nanpercentile(reference[feature], [0.5, 99.5])
    for i, (name, frame) in enumerate([("Обучение", reference), ("Новые данные", current)]):
        fig.add_trace(go.Histogram(x=frame[feature].clip(lo, hi), histnorm="percent", name=name,
                                   marker=dict(color=viz.SERIES[i]), xbins=dict(start=lo, end=hi, size=(hi - lo) / 25)))
    fig.update_layout(barmode="group", bargap=0.15)
else:
    ref_share = reference[feature].value_counts(normalize=True).head(12)
    cur_share = current[feature].value_counts(normalize=True).reindex(ref_share.index).fillna(0)
    for i, (name, share) in enumerate([("Обучение", ref_share), ("Новые данные", cur_share)]):
        fig.add_trace(go.Bar(x=[ui.FUEL_RU.get(s, ui.STYLE_RU.get(s, ui.TRANSMISSION_RU.get(s, s))) for s in share.index],
                             y=share.values * 100, name=name, marker=dict(color=viz.SERIES[i])))
    fig.update_layout(bargap=0.3)
fig.update_layout(**viz.plotly_layout(height=360, title=f"{LABELS[feature]}: обучение vs новые данные"))
fig.update_yaxes(ticksuffix="%", title="Доля объявлений")
st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

if "prediction_drift" in report:
    p = report["prediction_drift"]
    st.caption(f"Дрейф предсказаний: PSI {p['psi']:.3f}; медианная оценка {fmt.eur(p['ref_median'])} → "
               f"{fmt.eur(p['cur_median'])}.")
st.caption("Проверку можно запускать по расписанию: `python -m car_advisor.monitoring.drift --dataset log` "
           "или `GET /monitoring/drift` из n8n.")
