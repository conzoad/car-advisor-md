import json
from pathlib import Path

import streamlit as st
import ui

from car_advisor import config, fmt
from car_advisor.agent.service import AgentRequest, run_agent
from car_advisor.agent.tools import ACTIONS, ToolBox
from car_advisor.data import database as db

ui.page_header("AI-агент", "Агент сам решает, какие инструменты вызвать — база объявлений, ML-модель, NHTSA, курс НБМ, "
               "отчёт, согласование в n8n — анализирует результат модели и рекомендует действие")
if not ui.model_ready():
    st.stop()

cats = ui.predictor().categories
llm = config.llm_available()
if config.llm_backend() == "local":
    st.success(f"Режим: LLM-агент на локальной модели `{config.LOCAL_LLM_MODEL}` (llama.cpp, {config.LOCAL_LLM_URL}). "
               "Модель планирует шаги и вызывает инструменты сама.", icon=":material/psychology:")
elif llm:
    st.success(f"Режим: LLM-агент Claude (`{config.ANTHROPIC_MODEL}`, effort = {config.AGENT_EFFORT}). "
               "Модель планирует шаги и вызывает инструменты сама.", icon=":material/psychology:")
else:
    st.info("Режим: офлайн-агент — детерминированный планировщик с теми же инструментами и правилами решения. "
            "Чтобы включить LLM-агента, укажите в файле `.env` `ANTHROPIC_API_KEY` (Claude) или `LOCAL_LLM_URL` "
            "(локальная модель) и перезапустите приложение.", icon=":material/info:")

with st.expander("Инструменты агента"):
    for name in ToolBox.TOOL_NAMES:
        doc = (getattr(ToolBox, name).__doc__ or "").strip().split("\n")[0]
        st.markdown(f"- `{name}` — {doc}")

EXAMPLES = [
    "Подбери семейный универсал до 8000 евро, дизель, автомат, не старше 2010 года",
    "Ищу кроссовер Toyota или Hyundai до 250 000 лей, бензин, автомат",
    "Нужен недорогой хэтчбек для города до 5000 евро, пробег до 200 тыс",
]
prefill = st.session_state.pop("agent_prefill", None)
if prefill:
    st.session_state.agent_task = "evaluate"
    car = prefill["car"]
    for key in ["make", "model", "year", "style", "fuel_type", "transmission", "distance_km", "engine_cc"]:
        st.session_state[f"a_{key}"] = car[key]
    st.session_state.a_asking = int(prefill["asking"] or 0)
st.session_state.setdefault("agent_task", "select_text")
for key, value in {"a_make": "Volkswagen", "a_model": "Passat", "a_year": 2014, "a_style": "Universal",
                   "a_fuel_type": "Diesel", "a_transmission": "Automatic", "a_distance_km": 210_000,
                   "a_engine_cc": 2000, "a_asking": 11_500}.items():
    st.session_state.setdefault(key, value)

task = st.segmented_control("Что сделать", ["select_text", "evaluate", "select_form"], key="agent_task",
                            format_func={"select_text": "Запрос своими словами", "evaluate": "Оценить автомобиль",
                                         "select_form": "Подобрать по параметрам"}.get, required=True)
request = AgentRequest()
with st.container(border=True):
    if task == "select_text":
        chosen = st.pills("Примеры", EXAMPLES, label_visibility="collapsed")
        text = st.text_area("Запрос", value=chosen or "", height=90,
                            placeholder="Например: подбери надёжный седан до 9000 евро, автомат, не старше 2012")
        if not llm:
            st.caption("В офлайн-режиме свободный текст понимается как запрос на подбор (бюджет, кузов, топливо, КПП, "
                       "год, марки). Для оценки конкретного авто выберите «Оценить автомобиль».")
        request = AgentRequest(text=text, task=None if llm else "select")
    elif task == "evaluate":
        c1, c2, c3, c4 = st.columns(4)
        make = c1.selectbox("Марка", cats["make"], key="a_make")
        models = cats["models_by_make"].get(make, [])
        if st.session_state.a_model not in models:
            st.session_state.a_model = models[0]
        c2.selectbox("Модель", models, key="a_model")
        c3.number_input("Год", min_value=config.MIN_YEAR, max_value=config.SNAPSHOT_YEAR + 5, key="a_year")
        c4.selectbox("Кузов", cats["style"], key="a_style", format_func=lambda s: ui.STYLE_RU.get(s, s))
        c1.selectbox("Топливо", cats["fuel_type"], key="a_fuel_type", format_func=lambda s: ui.FUEL_RU.get(s, s))
        c2.selectbox("КПП", cats["transmission"], key="a_transmission",
                     format_func=lambda s: ui.TRANSMISSION_RU.get(s, s))
        c3.number_input("Пробег, км", min_value=0, max_value=1_000_000, step=5000, key="a_distance_km")
        c4.number_input("Двигатель, см³", min_value=0, max_value=7000, step=100, key="a_engine_cc")
        asking = st.number_input("Цена продавца, €", min_value=0, max_value=300_000, step=100, key="a_asking")
        note = st.text_input("Комментарий для агента (необязательно)", placeholder="Например: машина нужна для такси")
        car = {k: st.session_state[f"a_{k}"] for k in
               ["make", "model", "year", "style", "fuel_type", "transmission", "distance_km", "engine_cc"]}
        request = AgentRequest(text=note, task="evaluate", car=car, asking_price_eur=asking or None)
    else:
        c1, c2, c3 = st.columns(3)
        budget = c1.number_input("Бюджет до, €", min_value=500, max_value=100_000, value=9000, step=500)
        styles = c2.multiselect("Кузов", cats["style"], format_func=lambda s: ui.STYLE_RU.get(s, s),
                                placeholder="Любой")
        fuels = c3.multiselect("Топливо", cats["fuel_type"], format_func=lambda s: ui.FUEL_RU.get(s, s),
                               placeholder="Любое")
        transmission = c1.selectbox("КПП", [None, *cats["transmission"]],
                                    format_func=lambda s: "любая" if s is None else ui.TRANSMISSION_RU.get(s, s))
        year_min = c2.number_input("Год не старше", min_value=config.MIN_YEAR, max_value=config.SNAPSHOT_YEAR,
                                   value=2010)
        makes = c3.multiselect("Марки", cats["make"], placeholder="Все марки")
        prefs = {"budget_max_eur": budget, "body_styles": styles or None, "fuel_types": fuels or None,
                 "transmission": transmission, "year_min": year_min, "makes": makes or None}
        request = AgentRequest(task="select", preferences={k: v for k, v in prefs.items() if v is not None})

    c1, c2 = st.columns([1, 1])
    request.request_approval = c1.checkbox("Отправить рекомендацию на согласование менеджеру (n8n)",
                                           help="Human-in-the-loop: после одобрения менеджером n8n запишет сделку "
                                                "в Google Sheets и уведомит клиента")
    email = c2.text_input("Email клиента для уведомления", disabled=not request.request_approval)
    request.client_email = email or None
    run = st.button("Запустить агента", type="primary", icon=":material/play_arrow:")

if run:
    if not (request.text.strip() or request.car or request.preferences):
        st.warning("Опишите запрос или заполните форму.")
        st.stop()
    with st.status("Агент анализирует запрос…", expanded=False) as status:
        result = run_agent(request)
        status.update(label="Анализ завершён", state="complete")
    st.session_state.agent_result = result

result = st.session_state.get("agent_result")
if not result:
    st.stop()

for error in result["errors"]:
    st.warning(error, icon=":material/error:")

rec = result.get("recommendation")
if rec:
    with st.container(border=True):
        c1, c2 = st.columns([3, 2])
        with c1:
            ui.action_badge(rec["action"], ACTIONS[rec["action"]])
            st.markdown(f"#### {rec['summary']}")
        with c2:
            conf = {"high": "высокая", "medium": "средняя", "low": "низкая"}[rec["confidence"]]
            st.metric("Целевая цена", fmt.eur(rec["target_price_eur"]) if rec.get("target_price_eur") else "—",
                      help="Цена, к которой стоит стремиться в сделке")
            if rec.get("target_price_eur"):
                st.caption(f"{ui.mdl(rec['target_price_eur'])} · уверенность: {conf}")
        cols = st.columns(3)
        for col, (title, key) in zip(cols, [("Причины", "reasons"), ("Риски", "risks"), ("Следующие шаги", "next_steps")]):
            col.markdown(f"**{title}**")
            col.markdown("\n".join(f"- {x}" for x in rec.get(key, [])) or "—")

if result["final_text"] and (result["mode"] == "llm" or not rec):  # в офлайн-режиме текст дублирует карточку
    with st.chat_message("assistant", avatar=":material/smart_toy:"):
        st.markdown(result["final_text"])

c1, c2 = st.columns(2)
if result.get("report"):
    path = Path(result["report"]["path"])
    if path.exists():
        c1.download_button("Скачать отчёт агента (HTML)", path.read_bytes(), path.name, "text/html",
                           icon=":material/description:")
        c1.caption(f"Также доступен через API: {result['report']['url']}")
if result.get("approval"):
    approval = result["approval"]
    c2.info(f"{approval['message']} Заявка `{approval['approval_id'][:8]}`.", icon=":material/fact_check:")
    c2.page_link("views/approvals.py", label="Перейти к согласованиям", icon=":material/arrow_forward:")

usage = result.get("usage")
llm_name = "локальная модель " if result.get("llm_backend") == "local" else "Claude "
mode = llm_name + str(result.get("model")) if result["mode"] == "llm" else "офлайн-планировщик"
tool_calls = [t for t in result["trace"] if t["type"] == "tool_call"]
st.caption(f"Режим: {mode} · вызовов инструментов: {len(tool_calls)}"
           + (f" · токенов: {fmt.num(usage['input_tokens'])} вход / {fmt.num(usage['output_tokens'])} выход"
              if usage else ""))

with st.expander("Ход рассуждений агента (трассировка вызовов инструментов)"):
    step = 0
    for item in result["trace"]:
        if item["type"] == "text":
            st.markdown(f":gray[{item['text']}]")
        elif item["type"] == "tool_call":
            step += 1
            st.markdown(f"**{step}. Вызов `{item['tool']}`**")
            st.code(json.dumps(item["input"], ensure_ascii=False, indent=1), language="json")
        elif item["type"] == "tool_result":
            label = "Ошибка инструмента" if item.get("is_error") else "Результат"
            with st.popover(label, icon=":material/data_object:"):
                st.json(item["content"], expanded=2)
        else:
            st.markdown(f":orange[{item.get('text', item['type'])}]")

with st.expander("Последние запуски агента"):
    runs = db.recent_agent_runs(10)
    if not runs.empty:
        st.dataframe(runs[["created_at", "mode", "action", "summary", "request"]], hide_index=True,
                     column_config={"created_at": "Время", "mode": "Режим", "action": "Действие",
                                    "summary": "Итог", "request": "Запрос"})
