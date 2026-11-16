import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import ui

from car_advisor import config, fmt, viz
from car_advisor.agent.tools import ToolBox

ui.page_header("Подбор автомобиля", "Задайте бюджет и требования — система найдёт объявления, которые дешевле "
               "справедливой цены по оценке модели")
if not ui.model_ready():
    st.stop()

predictor = ui.predictor()
cats = predictor.categories

with st.container(border=True):
    c1, c2, c3 = st.columns(3)
    budget = c1.slider("Бюджет, €", 500, 60_000, (4_000, 10_000), step=500)
    rate = ui.eur_mdl_rate()
    if rate.get("available"):
        c1.caption(f"≈ {fmt.num(budget[0] * rate['rate'])} – {fmt.num(budget[1] * rate['rate'])} MDL "
                   f"(курс НБМ {rate['rate']} на {rate['date']})")
    styles = c2.multiselect("Тип кузова", cats["style"], format_func=lambda s: ui.STYLE_RU.get(s, s),
                            placeholder="Любой")
    fuels = c3.multiselect("Топливо", cats["fuel_type"], format_func=lambda s: ui.FUEL_RU.get(s, s),
                           placeholder="Любое")
    makes = c1.multiselect("Марки (необязательно)", cats["make"], placeholder="Все марки")
    transmission = c2.segmented_control("Коробка передач", cats["transmission"],
                                        format_func=lambda s: ui.TRANSMISSION_RU.get(s, s))
    year_min = c3.number_input("Год выпуска не старше", min_value=config.MIN_YEAR, max_value=config.SNAPSHOT_YEAR,
                               value=2008)
    max_km = c2.number_input("Пробег не более, км", min_value=0, max_value=1_000_000, value=250_000, step=10_000)
    sort_by = c3.selectbox("Сортировка", ["deal", "price", "year", "distance"],
                           format_func={"deal": "Самые выгодные", "price": "Дешевле", "year": "Новее",
                                        "distance": "Меньше пробег"}.get)

found = ToolBox().search_listings(budget_min_eur=budget[0], budget_max_eur=budget[1], makes=makes or None,
                                  body_styles=styles or None, fuel_types=fuels or None, transmission=transmission,
                                  year_min=year_min, max_distance_km=max_km or None, sort_by=sort_by, limit=20)
listings = found["listings"]
st.subheader(f"Найдено объявлений: {fmt.num(found['total_found'])}")
if not listings:
    st.info("Ничего не найдено — расширьте бюджет или ослабьте требования.", icon=":material/search_off:")
    st.stop()

table = pd.DataFrame(listings)
table["car"] = table["make"] + " " + table["model"]
table["deal"] = table["deal_pct"] * 100
view = table[["id", "car", "year", "distance_km", "fuel_type", "transmission", "price_eur", "fair_price_eur", "deal",
              "verdict_label"]]
selection = st.dataframe(
    view, hide_index=True, on_select="rerun", selection_mode="single-row",
    column_config={
        "id": "№", "car": "Автомобиль", "year": "Год",
        "distance_km": st.column_config.NumberColumn("Пробег, км", format="localized"),
        "fuel_type": "Топливо", "transmission": "КПП",
        "price_eur": st.column_config.NumberColumn("Цена, €", format="localized"),
        "fair_price_eur": st.column_config.NumberColumn("Оценка модели, €", format="localized"),
        "deal": st.column_config.NumberColumn("Дешевле оценки", format="%.0f%%"),
        "verdict_label": "Вердикт",
    },
)
st.caption("Оценка модели — out-of-fold: модель не видела объявление при обучении. Выберите строку, чтобы увидеть "
           "объяснение оценки.")

fig = go.Figure()
fig.add_trace(go.Scatter(x=table["fair_price_eur"], y=table["price_eur"], mode="markers",
                         marker=dict(size=10, color=viz.SERIES[0], line=dict(width=2, color="white")),
                         text=table["car"] + " " + table["year"].astype(str),
                         hovertemplate="%{text}<br>оценка %{x:,.0f} €<br>цена %{y:,.0f} €<extra></extra>",
                         showlegend=False))
lim = [min(table["fair_price_eur"].min(), table["price_eur"].min()) * 0.9,
       max(table["fair_price_eur"].max(), table["price_eur"].max()) * 1.05]
fig.add_trace(go.Scatter(x=lim, y=lim, mode="lines", line=dict(color=viz.MUTED, width=1), hoverinfo="skip",
                         showlegend=False))
fig.update_layout(**viz.plotly_layout(height=340, title="Карта выгодности: ниже линии — дешевле справедливой цены"))
fig.update_xaxes(title="Оценка модели, €", tickformat=",.0f")
fig.update_yaxes(title="Цена продавца, €", tickformat=",.0f")
st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

rows = selection.selection.rows if selection else []
if rows:
    item = listings[rows[0]]
    st.subheader(f"№ {item['id']}: {item['make']} {item['model']}, {item['year']}")
    car = {k: item[k] for k in ["make", "model", "year", "distance_km", "engine_cc", "fuel_type", "transmission"]}
    car.update(style=item["style"], listing_year=config.SNAPSHOT_YEAR)
    result = predictor.valuate(car, asking_price=item["price_eur"])
    st.caption("Ниже — объяснение модели, обученной на всех объявлениях; оценка в таблице — out-of-fold, "
               "поэтому цифры могут немного отличаться.")
    ui.show_valuation(result)
    if st.button("Проанализировать с AI-агентом", icon=":material/smart_toy:", type="primary"):
        st.session_state.agent_prefill = {"task": "evaluate", "car": car, "asking": item["price_eur"]}
        st.switch_page("views/agent.py")
