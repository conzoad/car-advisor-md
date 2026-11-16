import json

import requests
import streamlit as st
import ui

from car_advisor import config, fmt
from car_advisor.data import database as db
from car_advisor.integrations import n8n

ui.page_header("Согласования (human-in-the-loop)", "Заявки AI-агента ждут решения менеджера. Если заявка пришла через "
               "n8n, решение продолжает workflow (запись в Google Sheets, письмо клиенту); иначе фиксируется в БД")

with st.expander("Как устроен процесс"):
    st.graphviz_chart("""
    digraph { rankdir=LR; bgcolor="transparent"; node [shape=box, style=rounded, fontname="sans-serif", fontsize=11, color="#898781", fontcolor="#52514e"];
      edge [color="#898781", fontname="sans-serif", fontsize=9, fontcolor="#898781"];
      a [label="AI-агент\\nрекомендация"]; w [label="n8n Webhook"]; r [label="Регистрация заявки\\nв API"];
      m [label="Уведомление менеджеру\\n(email / Telegram)"]; wait [label="Wait: ожидание\\nрешения"];
      d [label="Решение менеджера\\n(ссылка или кнопка здесь)"]; s [label="Google Sheets +\\nписьмо клиенту"]; cb [label="Callback в API\\nстатус заявки"];
      a -> w -> r -> m -> wait; d -> wait [style=dashed]; wait -> s [label="одобрено"]; wait -> cb; s -> cb; }
    """, width="stretch")
    st.caption(f"n8n: {'подключён — ' + config.N8N_WEBHOOK_URL if config.N8N_WEBHOOK_URL else 'не настроен (N8N_WEBHOOK_URL), заявки решаются здесь'}")

status_filter = st.segmented_control("Статус", ["pending", "approved", "rejected"], default="pending",
                                     format_func={"pending": "Ожидают", "approved": "Одобрены",
                                                  "rejected": "Отклонены"}.get)
approvals = db.list_approvals(status_filter)
if approvals.empty:
    st.info("Заявок нет. Создайте заявку на странице «AI-агент», отметив «Отправить на согласование».",
            icon=":material/inbox:")
    st.stop()


def decide(row, decision: str, comment: str) -> None:
    if row["resume_url"]:
        # продолжение ожидающего workflow n8n: дальнейшие шаги (Sheets, email, callback) выполнит n8n
        try:
            response = requests.get(n8n.internal_resume_url(row["resume_url"]),
                                    params={"decision": decision, "decided_by": "streamlit",
                                                               "comment": comment}, timeout=config.HTTP_TIMEOUT)
            response.raise_for_status()
            st.toast("Решение передано в n8n", icon=":material/send:")
        except requests.RequestException as exc:
            st.error(f"n8n недоступен ({exc}). Решение записано только в БД.")
            db.update_approval(row["id"], status=decision, decided_by="streamlit", comment=comment)
    else:
        db.update_approval(row["id"], status=decision, decided_by="streamlit", comment=comment)
        st.toast("Решение сохранено", icon=":material/check:")


for _, row in approvals.iterrows():
    payload = json.loads(row["payload_json"] or "{}")
    with st.container(border=True):
        c1, c2 = st.columns([3, 2])
        with c1:
            ui.action_badge(row["action"], payload.get("action_label", row["action"]))
            st.markdown(f"**{row['summary']}**")
            car = payload.get("car")
            if car:
                st.markdown(f"{car['make']} {car['model']}, {car['year']} · {fmt.km(car['distance_km'])} · "
                            f"цена продавца {fmt.eur(payload.get('asking_price_eur'))} · "
                            f"оценка {fmt.eur(payload.get('fair_price_eur'))}")
            if payload.get("listing_ids"):
                st.markdown("Объявления: " + ", ".join(f"№ {i}" for i in payload["listing_ids"]))
            if payload.get("target_price_eur"):
                st.markdown(f"Целевая цена: **{fmt.eur(payload['target_price_eur'])}** {ui.mdl(payload['target_price_eur'])}")
            st.caption(f"Заявка {row['id'][:8]} · {row['created_at']} · канал: {row['channel']}"
                       + (f" · клиент: {payload['client_email']}" if payload.get("client_email") else ""))
        with c2:
            if row["status"] == "pending":
                comment = st.text_input("Комментарий", key=f"c_{row['id']}", label_visibility="collapsed",
                                        placeholder="Комментарий менеджера")
                b1, b2 = st.columns(2)
                if b1.button("Одобрить", key=f"a_{row['id']}", type="primary", icon=":material/check:"):
                    decide(row, "approved", comment)
                    st.rerun()
                if b2.button("Отклонить", key=f"r_{row['id']}", icon=":material/close:"):
                    decide(row, "rejected", comment)
                    st.rerun()
            else:
                st.markdown(f"**{'Одобрена' if row['status'] == 'approved' else 'Отклонена'}** "
                            f"({row['decided_by'] or '—'}, {row['updated_at']})")
                if row["comment"]:
                    st.caption(row["comment"])
            if payload.get("report_url"):
                st.caption(f"Отчёт: {payload['report_url']}")
