import json

import pytest

from car_advisor.agent.parsing import parse_preferences
from tests.conftest import requires_model

CAR = {"make": "BMW", "model": "5 Series", "year": 2012, "style": "Sedan", "distance_km": 230_000,
       "engine_cc": 2000, "fuel_type": "Diesel", "transmission": "Automatic"}


def test_parse_preferences_ru():
    prefs = parse_preferences("Нужен семейный универсал до 8 тыс. евро, дизель, автомат, не старше 2010 года")
    assert prefs["budget_max_eur"] == 8000
    assert prefs["year_min"] == 2010
    assert prefs["fuel_types"] == ["Diesel"]
    assert prefs["transmission"] == "Automatic"
    assert "Universal" in prefs["body_styles"]
    prefs = parse_preferences("кроссовер тойота или хюндай до 250 000 лей, пробег до 150 тыс")
    assert prefs["budget_max_mdl"] == 250_000
    assert prefs["max_distance_km"] == 150_000
    assert set(prefs["makes"]) == {"Toyota", "Hyundai"}


@requires_model
@pytest.mark.parametrize("asking, action", [(8_000, "VERIFY"), (60_000, "AVOID")])
def test_offline_agent_maps_verdict_to_action(asking, action, offline_integrations):
    from car_advisor.agent.service import AgentRequest, run_agent

    result = run_agent(AgentRequest(task="evaluate", car=CAR, asking_price_eur=asking), mode="offline")
    assert result["recommendation"]["action"] == action
    tools = [t["tool"] for t in result["trace"] if t["type"] == "tool_call"]
    assert tools[:3] == ["estimate_price", "get_market_stats", "check_recalls"]
    assert tools[-1] == "submit_recommendation"


@requires_model
def test_offline_agent_select_with_approval(offline_integrations):
    from car_advisor.agent.service import AgentRequest, run_agent
    from car_advisor.data import database as db

    result = run_agent(AgentRequest(text="универсал до 9000 евро, дизель, не старше 2010", task="select",
                                    request_approval=True, client_email="client@example.com"), mode="offline")
    rec = result["recommendation"]
    assert rec["action"] in {"BUY", "NEGOTIATE"} and rec["listing_ids"]
    approval = db.get_approval(result["approval"]["approval_id"])
    assert approval["status"] == "pending" and approval["channel"] == "local"
    assert result["report"] and result["report"]["url"].endswith(result["report"]["report_id"])


def scripted_messages_api(seen: list):
    """Имитация Messages API: два шага с вызовами инструментов, затем итоговый текст. Запросы пишутся в seen."""
    import httpx2

    script = [
        {"content": [{"type": "tool_use", "id": "t1", "name": "estimate_price",
                      "input": {**{k: CAR[k] for k in ["make", "model", "year", "distance_km", "engine_cc", "fuel_type",
                                                        "transmission"]}, "body_style": "Sedan", "asking_price_eur": 19000}},
                     {"type": "tool_use", "id": "t2", "name": "check_recalls",
                      "input": {"make": "BMW", "model": "5 Series", "year": 2012}}], "stop_reason": "tool_use"},
        {"content": [{"type": "tool_use", "id": "t3", "name": "submit_recommendation",
                      "input": {"action": "NEGOTIATE", "confidence": "medium", "summary": "Торговаться",
                                "reasons": ["выше рынка"], "risks": ["отзывы"], "next_steps": ["торг"]}}],
         "stop_reason": "tool_use"},
        {"content": [{"type": "text", "text": "Торговаться."}], "stop_reason": "end_turn"},
    ]

    def handler(request):
        body = json.loads(request.content)
        seen.append((request, body))
        step = script[len(seen) - 1]
        return httpx2.Response(200, json={"id": f"m{len(seen)}", "type": "message", "role": "assistant",
                                          "model": body["model"], "content": step["content"],
                                          "stop_reason": step["stop_reason"], "stop_sequence": None,
                                          "usage": {"input_tokens": 10, "output_tokens": 5}})

    return httpx2.MockTransport(handler)


@requires_model
def test_llm_agent_loop_with_mocked_api(offline_integrations):
    """Цикл tool runner Claude SDK на имитации Messages API: вызов инструментов, трассировка, заголовки."""
    import anthropic
    from anthropic import DefaultHttpxClient

    from car_advisor.agent.llm_agent import run_llm_agent
    from car_advisor.agent.tools import AgentContext, ToolBox

    seen = []
    client = anthropic.Anthropic(api_key="test", http_client=DefaultHttpxClient(transport=scripted_messages_api(seen)))
    toolbox = ToolBox(AgentContext())
    out = run_llm_agent("Оцени BMW", toolbox, client=client, backend="claude")

    assert out["final_text"] == "Торговаться."
    assert toolbox.ctx.recommendation["action"] == "NEGOTIATE"
    assert toolbox.ctx.valuations and toolbox.ctx.valuations[0]["verdict"] in {"above_market", "overpriced"}
    request, first = seen[0]
    assert "server-side-fallback-2026-07-01" in request.headers["anthropic-beta"]
    assert first["fallbacks"] == "default" and first["thinking"] == {"type": "adaptive"}
    assert len(first["tools"]) == 8
    # оба результата параллельных вызовов возвращаются в одном сообщении
    assert [c["tool_use_id"] for c in seen[1][1]["messages"][-1]["content"]] == ["t1", "t2"]


@requires_model
def test_local_llm_agent_talks_to_llama_server(offline_integrations, monkeypatch):
    """Локальная модель: тот же цикл инструментов через Anthropic-совместимый API llama-server,
    без серверных функций Claude (thinking, effort, fallbacks)."""
    import functools

    import anthropic
    from anthropic import DefaultHttpxClient

    from car_advisor import config
    from car_advisor.agent.llm_agent import run_llm_agent
    from car_advisor.agent.tools import AgentContext, ToolBox

    seen = []
    monkeypatch.setattr(config, "LOCAL_LLM_URL", "http://192.168.1.50:8080")
    monkeypatch.setattr(config, "LOCAL_LLM_API_KEY", "secret")
    monkeypatch.setattr(anthropic, "Anthropic", functools.partial(
        anthropic.Anthropic, http_client=DefaultHttpxClient(transport=scripted_messages_api(seen))))
    toolbox = ToolBox(AgentContext())
    out = run_llm_agent("Оцени BMW", toolbox)

    assert out["final_text"] == "Торговаться." and out["model"] == "qwen3.6-35b-a3b"
    assert toolbox.ctx.recommendation["action"] == "NEGOTIATE"
    request, first = seen[0]
    assert str(request.url).startswith("http://192.168.1.50:8080/v1/messages")
    # anthropic 1.x передаёт ключ в x-api-key, 2.x — в Authorization: Bearer; llama-server принимает оба
    assert (request.headers.get("x-api-key") == "secret"
            or request.headers.get("authorization") == "Bearer secret")
    assert "server-side-fallback" not in request.headers.get("anthropic-beta", "")
    assert first["model"] == "qwen3.6-35b-a3b" and len(first["tools"]) == 8
    assert not {"thinking", "output_config", "fallbacks"} & first.keys()


@requires_model
def test_unreachable_local_llm_falls_back_to_offline(offline_integrations, monkeypatch):
    from car_advisor import config
    from car_advisor.agent.service import AgentRequest, run_agent

    monkeypatch.setattr(config, "LOCAL_LLM_URL", "http://127.0.0.1:9")  # порт закрыт: ПК с моделью «выключен»
    result = run_agent(AgentRequest(task="evaluate", car=CAR, asking_price_eur=60_000))

    assert result["mode"] == "offline" and result["llm_backend"] is None
    assert result["recommendation"]["action"] == "AVOID"
    assert "локальная модель недоступна" in result["errors"][0]


def test_approval_ignores_email_the_user_did_not_give():
    """LLM иногда подставляет «user@example.com»: в заявку попадает только email, указанный пользователем."""
    from car_advisor.agent.tools import AgentContext, ToolBox
    from car_advisor.data import database as db

    invented = ToolBox(AgentContext(known_emails=set())).request_manager_approval(
        action="BUY", summary="тест", client_email="user@example.com")
    given = ToolBox(AgentContext(known_emails={"client@example.com"})).request_manager_approval(
        action="BUY", summary="тест", client_email="Client@Example.com")

    def payload(result):
        return json.loads(db.get_approval(result["approval_id"])["payload_json"])

    assert payload(invented).get("client_email") is None
    assert payload(given)["client_email"] == "Client@Example.com"


def test_suspicious_mileage_rule():
    from car_advisor.agent.tools import suspicious_mileage

    assert suspicious_mileage(2014, 5_888)            # 7 лет, ≈840 км в год
    assert not suspicious_mileage(2014, 120_000)
    assert not suspicious_mileage(2020, 2_000)        # новому авто малый пробег простителен


@requires_model
def test_select_does_not_recommend_suspicious_mileage(offline_integrations):
    """В выдаче поиска такие объявления помечены risk, и офлайн-агент не делает их «лучшим вариантом»."""
    from car_advisor.agent.service import AgentRequest, run_agent
    from car_advisor.agent.tools import suspicious_mileage

    result = run_agent(AgentRequest(text="Подбери семейный универсал до 8000 евро, дизель, автомат, "
                                         "не старше 2010 года", task="select"), mode="offline")
    found = {x["id"]: x for s in result["searches"] for x in s["listings"]}
    assert all(bool(x.get("risk")) == bool(suspicious_mileage(x["year"], x["distance_km"])) for x in found.values())
    best = found[result["recommendation"]["listing_ids"][0]]
    assert result["recommendation"]["action"] == "VERIFY" or not best.get("risk")


def test_negotiate_only_downwards_and_above_market():
    """LLM выбирал «торговаться» до цены выше цены продавца — инструмент возвращает ошибку, решение не сохраняется."""
    from car_advisor.agent.tools import AgentContext, ToolBox

    def toolbox(verdict: str) -> ToolBox:
        return ToolBox(AgentContext(valuations=[{"asking_price_eur": 10_900, "fair_price_eur": 12_091,
                                                 "verdict": verdict, "verdict_label": verdict}]))

    common = {"confidence": "medium", "summary": "s", "reasons": ["r"], "risks": [], "next_steps": ["n"]}
    below = toolbox("below_market")
    assert below.submit_recommendation(action="NEGOTIATE", target_price_eur=10_000, **common)["saved"] is False
    assert below.ctx.recommendation is None
    assert below.submit_recommendation(action="BUY", target_price_eur=12_091, **common)["saved"] is True
    assert below.ctx.recommendation["target_price_eur"] == 10_900  # не дороже цены продавца

    above = toolbox("above_market")
    assert above.submit_recommendation(action="NEGOTIATE", target_price_eur=11_500, **common)["saved"] is False
    assert above.submit_recommendation(action="NEGOTIATE", target_price_eur=10_000, **common)["saved"] is True
