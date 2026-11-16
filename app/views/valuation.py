import pandas as pd
import streamlit as st
import ui

from car_advisor import config, fmt
from car_advisor.data import database as db

ui.page_header("Оценка автомобиля", "Введите параметры автомобиля — модель оценит справедливую рыночную цену, "
               "сравнит её с ценой продавца и объяснит результат")
if not ui.model_ready():
    st.stop()

predictor = ui.predictor()
cats = predictor.categories
df = ui.listings()


def typical_values(make: str, model: str) -> dict:
    """Типичные параметры модели из базы — подставляются в форму при выборе модели."""
    part = df[(df["make"] == make) & (df["model"] == model)]
    if part.empty:
        return {}
    mode = lambda col: part[col].mode().iloc[0]  # noqa: E731
    return {"style": mode("style"), "fuel_type": mode("fuel_type"), "transmission": mode("transmission"),
            "engine_cc": int(part["engine_cc"].median() // 100 * 100), "year": int(part["year"].median()),
            "distance_km": int(part["distance_km"].median() // 1000 * 1000)}


def apply_defaults() -> None:
    for key, value in typical_values(st.session_state.v_make, st.session_state.v_model).items():
        st.session_state[f"v_{key}"] = value


if "v_make" not in st.session_state:
    st.session_state.v_make = "Volkswagen"
    st.session_state.v_model = "Passat"
    apply_defaults()

with st.container(border=True):
    c1, c2, c3 = st.columns(3)
    make = c1.selectbox("Марка", cats["make"], key="v_make",
                        on_change=lambda: (st.session_state.update(v_model=cats["models_by_make"][st.session_state.v_make][0]),
                                           apply_defaults()))
    c2.selectbox("Модель", cats["models_by_make"][make], key="v_model", on_change=apply_defaults)
    c3.number_input("Год выпуска", min_value=config.MIN_YEAR, max_value=config.SNAPSHOT_YEAR + 5, key="v_year")
    c1.selectbox("Тип кузова", cats["style"], key="v_style", format_func=lambda s: ui.STYLE_RU.get(s, s))
    c2.selectbox("Топливо", cats["fuel_type"], key="v_fuel_type", format_func=lambda s: ui.FUEL_RU.get(s, s))
    c3.segmented_control("Коробка передач", cats["transmission"], key="v_transmission",
                         format_func=lambda s: ui.TRANSMISSION_RU.get(s, s))
    c1.number_input("Пробег, км", min_value=0, max_value=1_000_000, step=5000, key="v_distance_km")
    c2.number_input("Объём двигателя, см³", min_value=0, max_value=7000, step=100, key="v_engine_cc",
                    help="2.0 л = 2000 см³; для электромобиля — 0")
    asking = c3.number_input("Цена продавца, € (необязательно)", min_value=0, max_value=300_000, step=100, value=None,
                             help="Если указать — модель скажет, выгодно ли предложение")
    with st.expander("Дополнительно"):
        listing_year = st.number_input("Год объявления", min_value=config.SNAPSHOT_YEAR - 5,
                                       max_value=config.SNAPSHOT_YEAR + 10, value=config.SNAPSHOT_YEAR,
                                       help="Возраст авто = год объявления − год выпуска. Уровень цен в модели "
                                            f"соответствует рынку {config.SNAPSHOT_YEAR} года.")
    submitted = st.button("Оценить", type="primary", icon=":material/calculate:")

if submitted:
    car = {k: st.session_state[f"v_{k}"] for k in
           ["make", "model", "year", "style", "fuel_type", "transmission", "distance_km", "engine_cc"]}
    car["listing_year"] = listing_year
    try:
        result = predictor.valuate(car, asking_price=asking or None)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
    db.log_prediction(result["car"], result["fair_price_eur"], result.get("verdict"), asking or None,
                      source="app", model_version=predictor.version)
    st.session_state.last_valuation = result

result = st.session_state.get("last_valuation")
if result:
    car = result["car"]
    st.subheader(f"{car['make']} {car['model']}, {car['year']}")
    ui.show_valuation(result)

    similar = df[(df["make"] == car["make"]) & (df["model"] == car["model"]) & df["year"].between(car["year"] - 1, car["year"] + 1)]
    same_config = similar[(similar["fuel_type"] == car["fuel_type"]) & (similar["transmission"] == car["transmission"])]
    if len(same_config) >= 5:  # сначала сравниваем с той же комплектацией топлива и КПП
        similar = same_config
    if len(similar):
        st.subheader(f"Похожие объявления в базе ({len(similar)})")
        st.caption("Та же модель ±1 год; сначала — ближайшие по пробегу.")
        cols = ["id", "year", "distance_km", "engine_cc", "fuel_type", "transmission", "price_eur", "fair_price_eur", "verdict"]
        closeness = (similar["distance_km"] - car["distance_km"]).abs()
        table = similar.assign(_d=closeness).sort_values("_d")[cols].head(20)
        table["verdict"] = table["verdict"].map(lambda v: ui.VERDICTS[v]["label"])
        st.dataframe(table, hide_index=True,
                     column_config={
                         "id": "№", "year": "Год", "distance_km": st.column_config.NumberColumn("Пробег, км", format="localized"),
                         "engine_cc": "Двигатель, см³", "fuel_type": "Топливо", "transmission": "КПП",
                         "price_eur": st.column_config.NumberColumn("Цена, €", format="localized"),
                         "fair_price_eur": st.column_config.NumberColumn("Оценка модели, €", format="localized"),
                         "verdict": st.column_config.TextColumn("Вердикт"),
                     })

    if st.button("Спросить AI-агента об этом автомобиле", icon=":material/smart_toy:"):
        st.session_state.agent_prefill = {"task": "evaluate", "car": car, "asking": result.get("asking_price_eur")}
        st.switch_page("views/agent.py")

st.divider()
st.subheader("Пакетная оценка новых объявлений")
st.caption("CSV с колонками make, model, year, style, distance_km, engine_cc, fuel_type, transmission "
           "(+ необязательно price_eur — цена продавца, listing_year).")
c1, c2 = st.columns([2, 1])
uploaded = c1.file_uploader("Файл CSV", type="csv", label_visibility="collapsed")
use_demo = c2.button("Демо: отложенные новые объявления", icon=":material/dataset:",
                     help="1 647 реальных объявлений, которые модель не видела при обучении")
batch = pd.read_csv(uploaded) if uploaded else pd.read_csv(config.NEW_LISTINGS_CSV) if use_demo else None
if batch is not None:
    try:
        out = predictor.valuate_frame(batch, asking_col="price_eur" if "price_eur" in batch else None)
    except (KeyError, ValueError) as exc:
        st.error(f"Не удалось оценить файл: {exc}")
        st.stop()
    if "verdict" in out:
        counts = out["verdict"].map(lambda v: ui.VERDICTS[v]["label"]).value_counts()
        st.write(" · ".join(f"{k}: **{v}**" for k, v in counts.items()))
        ape = (out["fair_price_eur"] - out["price_eur"]).abs() / out["price_eur"]
        st.caption(f"Медианное отклонение оценки от цены продавца: {ape.median():.1%}")
    st.dataframe(out.head(500), hide_index=True)
    st.download_button("Скачать результат (CSV)", out.to_csv(index=False).encode("utf-8"), "valuations.csv",
                       "text/csv", icon=":material/download:")
    st.caption(f"Оценено объявлений: {fmt.num(len(out))}")
