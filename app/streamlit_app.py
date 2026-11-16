"""Веб-приложение Car Advisor MD. Запуск: streamlit run app/streamlit_app.py"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # пакет car_advisor доступен и без `pip install -e .`
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="Car Advisor MD", page_icon=":material/directions_car:", layout="wide")

pages = {
    "Покупателю": [
        st.Page("views/home.py", title="Обзор", icon=":material/home:", default=True),
        st.Page("views/valuation.py", title="Оценка автомобиля", icon=":material/sell:"),
        st.Page("views/selection.py", title="Подбор автомобиля", icon=":material/search:"),
        st.Page("views/agent.py", title="AI-агент", icon=":material/smart_toy:"),
    ],
    "Аналитика": [
        st.Page("views/market.py", title="Рынок (дашборд)", icon=":material/dashboard:"),
        st.Page("views/models.py", title="Модели и XAI", icon=":material/model_training:"),
        st.Page("views/quality.py", title="Качество данных", icon=":material/cleaning_services:"),
        st.Page("views/monitoring.py", title="Мониторинг дрейфа", icon=":material/monitoring:"),
    ],
    "Операции": [
        st.Page("views/approvals.py", title="Согласования (HITL)", icon=":material/fact_check:"),
    ],
}
page = st.navigation(pages)

import ui  # noqa: E402  (после set_page_config: модуль использует кэш Streamlit)

if not ui.database_ready():
    st.stop()
page.run()
