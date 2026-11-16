import plotly.graph_objects as go
import streamlit as st
import ui

from car_advisor import config, fmt, viz

ui.page_header("Рынок подержанных автомобилей Молдовы", f"Дашборд по очищенным объявлениям 999.md (срез "
               f"{config.SNAPSHOT_YEAR} года)")
df = ui.listings()
if df.empty:
    st.error("База пуста — выполните `python -m car_advisor.pipeline`.")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
makes = c1.multiselect("Марки", sorted(df["make"].unique()), placeholder="Все марки")
years = c2.slider("Год выпуска", int(df["year"].min()), int(df["year"].max()), (2000, int(df["year"].max())))
fuels = c3.multiselect("Топливо", sorted(df["fuel_type"].unique()), placeholder="Любое",
                       format_func=lambda s: ui.FUEL_RU.get(s, s))
styles = c4.multiselect("Кузов", sorted(df["style"].unique()), placeholder="Любой",
                        format_func=lambda s: ui.STYLE_RU.get(s, s))
data = df[df["year"].between(*years)]
if makes:
    data = data[data["make"].isin(makes)]
if fuels:
    data = data[data["fuel_type"].isin(fuels)]
if styles:
    data = data[data["style"].isin(styles)]
if data.empty:
    st.info("Нет объявлений для выбранных фильтров.")
    st.stop()

k = st.columns(4)
k[0].metric("Объявлений", fmt.num(len(data)), border=True)
k[1].metric("Медианная цена", fmt.eur(data["price_eur"].median()), border=True)
k[2].metric("Медианный пробег", fmt.km(data["distance_km"].median()), border=True)
k[3].metric("Доля автоматов", f"{(data['transmission'] == 'Automatic').mean():.0%}", border=True)


def layout(fig: go.Figure, title: str, height: int = 330) -> go.Figure:
    fig.update_layout(**viz.plotly_layout(height=height, title=title))
    return fig


left, right = st.columns(2)
with left:
    fig = go.Figure(go.Histogram(x=data["price_eur"].clip(upper=data["price_eur"].quantile(0.99)), nbinsx=50,
                                 marker=dict(color=viz.SERIES[0], line=dict(width=1, color="rgba(255,255,255,0.6)")),
                                 hovertemplate="%{x} €: %{y} объявлений<extra></extra>"))
    fig.update_xaxes(title="Цена, €", tickformat=",.0f")
    fig.update_yaxes(title="Объявлений")
    st.plotly_chart(layout(fig, "Распределение цен"), width="stretch")
    st.caption("Цены выше 99-го перцентиля собраны в последний столбец.")
with right:
    by_age = data[data["age"] <= 30].groupby(["age", "transmission"])["price_eur"].median().unstack()
    fig = go.Figure()
    for i, col in enumerate(["Automatic", "Manual"]):
        if col in by_age:
            fig.add_trace(go.Scatter(x=by_age.index, y=by_age[col], mode="lines", name=ui.TRANSMISSION_RU[col],
                                     line=dict(width=2, color=viz.SERIES[i]),
                                     hovertemplate="%{x} лет: %{y:,.0f} €<extra>" + ui.TRANSMISSION_RU[col] + "</extra>"))
    fig.update_xaxes(title="Возраст автомобиля, лет")
    fig.update_yaxes(title="Медианная цена, €", tickformat=",.0f")
    st.plotly_chart(layout(fig, "Потеря стоимости с возрастом"), width="stretch")

left, right = st.columns(2)
with left:
    top = data.groupby("make").agg(n=("id", "size"), price=("price_eur", "median")).nlargest(15, "n").sort_values("n")
    fig = go.Figure(go.Bar(x=top["n"], y=top.index, orientation="h", marker=dict(color=viz.SERIES[0]),
                           customdata=top["price"], hovertemplate="%{y}: %{x} объявлений, медиана %{customdata:,.0f} €<extra></extra>"))
    fig.update_xaxes(title="Объявлений")
    st.plotly_chart(layout(fig, "Самые популярные марки", 420), width="stretch")
with right:
    by_style = data.groupby("style")["price_eur"].median().sort_values()
    fig = go.Figure(go.Bar(x=by_style.values, y=[ui.STYLE_RU.get(s, s) for s in by_style.index], orientation="h",
                           marker=dict(color=viz.SERIES[0]), hovertemplate="%{y}: %{x:,.0f} €<extra></extra>"))
    fig.update_xaxes(title="Медианная цена, €", tickformat=",.0f")
    st.plotly_chart(layout(fig, "Медианная цена по типу кузова", 420), width="stretch")

sample = data.sample(min(3000, len(data)), random_state=config.RANDOM_STATE)
fig = go.Figure()
for i, col in enumerate(["Automatic", "Manual"]):
    part = sample[sample["transmission"] == col]
    fig.add_trace(go.Scattergl(x=part["distance_km"], y=part["price_eur"], mode="markers", name=ui.TRANSMISSION_RU[col],
                               marker=dict(size=6, color=viz.SERIES[i], opacity=0.45),
                               text=part["make"] + " " + part["model"] + " " + part["year"].astype(str),
                               hovertemplate="%{text}<br>%{x:,.0f} км, %{y:,.0f} €<extra></extra>"))
fig.update_xaxes(title="Пробег, км", tickformat=",.0f")
fig.update_yaxes(title="Цена, €", type="log")
st.plotly_chart(layout(fig, "Цена и пробег (выборка до 3 000 объявлений, логарифмическая шкала цены)", 420),
                width="stretch")

with st.expander("Таблица данных"):
    cols = ["id", "make", "model", "year", "style", "distance_km", "engine_cc", "fuel_type", "transmission", "price_eur"]
    st.dataframe(data[cols].head(2000), hide_index=True)
    st.download_button("Скачать выборку (CSV)", data[cols].to_csv(index=False).encode("utf-8"), "listings.csv",
                       "text/csv", icon=":material/download:")
