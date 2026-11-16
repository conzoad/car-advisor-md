import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import ui

from car_advisor import fmt, viz
from car_advisor.data import database as db

ui.page_header("Качество данных", "Проверки и очистка сырых объявлений перед обучением модели")
report = ui.quality_report()
if report is None:
    st.error("Отчёт ещё не построен — выполните `python -m car_advisor.data.quality`.")
    st.stop()

k = st.columns(4)
k[0].metric("Сырых объявлений", fmt.num(report["rows_raw"]), border=True)
k[1].metric("После очистки", fmt.num(report["rows_clean"]), f"{report['rows_clean'] / report['rows_raw']:.1%} от исходных",
            delta_color="off", delta_arrow="off", border=True)
k[2].metric("Удалено", fmt.num(report["rows_dropped"]), border=True)
k[3].metric("Исправлено", fmt.num(report["rows_repaired"]), border=True)
st.caption(f"Из очищенных объявлений {fmt.num(report.get('rows_holdout', 0))} отложены как «новые» (не участвуют "
           f"в обучении) — на них проверяются предсказания и мониторинг.")

rules = pd.DataFrame(report["rules"])
rules["action_ru"] = rules["action"].map({"drop": "удаление", "repair": "исправление"})
active = rules[rules["count"] > 0].sort_values("count")
fig = go.Figure(go.Bar(x=active["count"], y=active["title"], orientation="h",
                       marker=dict(color=[viz.SERIES[0] if a == "drop" else viz.SERIES[2] for a in active["action"]]),
                       customdata=active["action_ru"], hovertemplate="%{y}<br>%{x} строк (%{customdata})<extra></extra>"))
fig.update_layout(**viz.plotly_layout(height=380, title="Сработавшие правила качества (синий — удаление, зелёный — исправление)",
                                      margin=dict(l=10, r=10, t=40, b=10)))
st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
st.dataframe(rules[["title", "action_ru", "count"]], hide_index=True,
             column_config={"title": "Правило", "action_ru": "Действие", "count": "Строк"})

st.subheader("Примеры найденных проблем")
rule = st.selectbox("Правило", rules.loc[rules["count"] > 0, "code"],
                    format_func=dict(zip(rules["code"], rules["title"])).get)
issues = db.read_table("quality_issues")
raw = ui.raw_listings().set_index("id")
examples = issues[issues["rule"] == rule].head(15)
table = raw.loc[examples["raw_id"]].reset_index().assign(details=examples["details"].to_numpy())
st.dataframe(table[["id", "make", "model", "year", "distance_km", "engine_cc", "fuel_type", "price_eur", "details"]],
             hide_index=True, column_config={"id": "№ строки", "make": "Марка", "model": "Модель", "year": "Год",
                                             "distance_km": "Пробег, км", "engine_cc": "Объём, см³",
                                             "fuel_type": "Топливо", "price_eur": "Цена, €", "details": "Что не так"})

st.subheader("До и после очистки")
before, after = report["before"]["numeric"], report["after"]["numeric"]
labels = {"year": "Год выпуска", "distance_km": "Пробег, км", "engine_cc": "Объём, см³", "price_eur": "Цена, €"}
rows = []
for col, label in labels.items():
    for stage, stats in (("до", before), ("после", after)):
        rows.append({"Показатель": label, "Этап": stage, "min": stats[col]["min"], "1%": stats[col]["1%"],
                     "медиана": stats[col]["50%"], "99%": stats[col]["99%"], "max": stats[col]["max"]})
st.dataframe(pd.DataFrame(rows), hide_index=True)
st.caption(f"Пропусков в исходных данных нет; точных дубликатов было {fmt.num(report['before']['duplicates'])}.")
