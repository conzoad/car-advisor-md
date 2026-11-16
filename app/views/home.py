import streamlit as st
import ui

from car_advisor import config, fmt

ui.page_header("Car Advisor MD", "Подбор автомобилей и оценка рыночной цены на основе машинного обучения — "
               "рынок подержанных авто Республики Молдова (открытые данные 999.md)")

if not ui.model_ready():
    st.stop()

card = ui.predictor().card
df = ui.listings()
test = card["test_metrics"]

cols = st.columns(4)
cols[0].metric("Объявлений в базе", fmt.num(len(df)), border=True)
cols[1].metric("Медианная цена", fmt.eur(df["price_eur"].median()), border=True)
cols[2].metric("Точность модели (MAE)", fmt.eur(test["mae"]), help="Средняя абсолютная ошибка на тестовой выборке",
               border=True)
cols[3].metric("Оценок с ошибкой ≤ 20%", f"{test['within_20pct']:.0%}", border=True)

st.markdown("""
Система помогает покупателю не переплатить за подержанный автомобиль:

1. **Оценивает справедливую рыночную цену** любого автомобиля ML-моделью и показывает типичный диапазон цен;
2. **объясняет оценку** — какие характеристики повышают или снижают цену (SHAP);
3. **подбирает выгодные предложения** из базы объявлений под бюджет и требования;
4. **AI-агент** анализирует результат модели, проверяет риски (отзывные кампании NHTSA, ликвидность),
   переводит цены в леи по курсу НБМ и рекомендует действие: покупать, торговаться, проверить или отказаться;
5. важные решения уходят **на согласование менеджеру** через n8n (human-in-the-loop) с записью в Google Sheets.
""")

c1, c2, c3 = st.columns(3)
with c1:
    st.page_link("views/valuation.py", label="Оценить автомобиль", icon=":material/sell:")
with c2:
    st.page_link("views/selection.py", label="Подобрать автомобиль", icon=":material/search:")
with c3:
    st.page_link("views/agent.py", label="Спросить AI-агента", icon=":material/smart_toy:")

st.subheader("Архитектура")
st.graphviz_chart("""
digraph {
  rankdir=LR; bgcolor="transparent"; node [shape=box, style="rounded", fontname="sans-serif", fontsize=11, color="#898781", fontcolor="#52514e"];
  edge [color="#898781", fontname="sans-serif", fontsize=9, fontcolor="#898781"];
  kaggle [label="Kaggle API\\n(999.md, CC0)"]; db [label="SQLite / PostgreSQL\\nlistings, журналы"];
  quality [label="Качество данных\\nEDA, очистка"]; ml [label="ML: 4 модели\\nCV, MLflow"]; xai [label="XAI: SHAP"];
  api [label="FastAPI"]; app [label="Streamlit"]; agent [label="AI-агент (LLM)\\n8 инструментов"];
  ext [label="NHTSA API\\nНБМ (курс MDL)"]; n8n [label="n8n: согласование\\n→ Google Sheets, email"]; human [label="Менеджер\\n(human-in-the-loop)"];
  kaggle -> db -> quality -> ml -> xai; ml -> api; ml -> app; xai -> app; db -> agent; ml -> agent; ext -> agent;
  app -> agent; api -> agent; agent -> n8n [label="заявка"]; n8n -> human; human -> n8n [label="решение"]; n8n -> api [label="callback"];
}
""", width="stretch")

meta = card["data"]
st.caption(f"Модель: {card['model_title']} ({card['version']}), выбрана и проверена на разбиении {fmt.num(meta['rows_train'])} / {fmt.num(meta['rows_test'])} (train / test), "
           f"итоговая обучена на всех {fmt.num(meta['rows_market'])} объявлениях; "
           f"данные — срез рынка {config.SNAPSHOT_YEAR} года ({config.KAGGLE_DATASET_URL}). "
           "Оценки отражают уровень цен на момент среза; модель учитывает возраст автомобиля, поэтому "
           "год объявления можно менять.")
