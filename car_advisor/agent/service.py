"""Точка входа AI-агента: выбор режима (Claude, локальная модель или офлайн), запуск, сохранение в БД.

Пример: python -m car_advisor.agent.service "Подбери универсал до 8000 евро, дизель, автомат"
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from typing import Any, Literal

from car_advisor import config
from car_advisor.agent.offline_agent import run_offline_agent
from car_advisor.agent.tools import EMAIL_RE, AgentContext, ToolBox
from car_advisor.data import database as db


@dataclass
class AgentRequest:
    text: str = ""
    task: Literal["evaluate", "select"] | None = None
    car: dict[str, Any] | None = None
    asking_price_eur: float | None = None
    preferences: dict[str, Any] | None = None
    request_approval: bool = False
    client_email: str | None = None

    def to_prompt(self) -> str:
        """Запрос пользователя для LLM: свободный текст + данные формы + явные флаги."""
        parts = [self.text.strip()] if self.text.strip() else []
        if self.task == "evaluate" and self.car:
            car = {k: v for k, v in self.car.items() if v is not None}
            parts.append("Оцени этот автомобиль: " + json.dumps(car, ensure_ascii=False))
            if self.asking_price_eur is not None:
                parts.append(f"Цена продавца: {self.asking_price_eur:.0f} €.")
        if self.task == "select" and self.preferences:
            parts.append("Критерии подбора: " + json.dumps(self.preferences, ensure_ascii=False))
        if self.request_approval:
            parts.append("Пользователь просит отправить итоговую рекомендацию на согласование менеджеру"
                         + (f" (email клиента: {self.client_email})." if self.client_email else "."))
        return "\n".join(parts)


def _llm_error_message(exc: Exception, backend: str | None) -> str:
    import anthropic

    if backend == "local":
        if isinstance(exc, anthropic.APIConnectionError):
            return f"локальная модель недоступна по адресу {config.LOCAL_LLM_URL} — запущен ли llama-server на ПК?"
        if isinstance(exc, anthropic.AuthenticationError):
            return "llama-server отклонил ключ — проверьте LOCAL_LLM_API_KEY"
        if isinstance(exc, anthropic.APIStatusError):
            return f"ошибка локальной модели {exc.status_code}: {exc.message}"
        return str(exc)
    if isinstance(exc, anthropic.AuthenticationError):
        return "ключ Claude API недействителен — проверьте ANTHROPIC_API_KEY"
    if isinstance(exc, anthropic.RateLimitError):
        return "превышен лимит запросов Claude API — повторите позже"
    if isinstance(exc, anthropic.APIStatusError):
        return f"ошибка Claude API {exc.status_code}: {exc.message}"
    if isinstance(exc, anthropic.APIConnectionError):
        return "нет соединения с Claude API"
    return str(exc)


def run_agent(request: AgentRequest, mode: Literal["auto", "llm", "offline"] = "auto") -> dict[str, Any]:
    import anthropic

    ctx = AgentContext()
    # email для уведомления клиента — только тот, что пользователь указал сам (поле формы или текст запроса)
    ctx.known_emails = {e.lower() for e in EMAIL_RE.findall(request.text or "")}
    if request.client_email:
        ctx.known_emails.add(request.client_email.strip().lower())
    toolbox = ToolBox(ctx)
    errors: list[str] = []
    use_llm = mode == "llm" or (mode == "auto" and config.llm_available())
    used_mode = "llm" if use_llm else "offline"
    backend = config.llm_backend() or "claude"
    out: dict[str, Any] | None = None

    if use_llm:
        from car_advisor.agent.llm_agent import run_llm_agent
        try:
            out = run_llm_agent(request.to_prompt(), toolbox, backend=backend)
        except anthropic.APIError as exc:
            errors.append(f"LLM-режим недоступен: {_llm_error_message(exc, backend)}.")
            touched = ctx.valuations or ctx.searches or ctx.approval
            if touched:  # инструменты уже выполнялись — не повторяем их в офлайн-режиме
                model = config.LOCAL_LLM_MODEL if backend == "local" else config.ANTHROPIC_MODEL
                out = {"final_text": "", "trace": [], "usage": None, "model": model}
            else:
                errors[-1] += " Запрос выполнен офлайн-агентом."
                used_mode = "offline"

    if out is None:
        try:
            out = run_offline_agent(request.task, request.text, request.car, request.asking_price_eur,
                                    request.preferences, request.request_approval, request.client_email, toolbox)
        except ValueError as exc:
            errors.append(str(exc))
            out = {"final_text": "", "trace": [], "usage": None, "model": "offline-planner"}

    result = {
        "run_id": ctx.run_id,
        "mode": used_mode,
        "llm_backend": backend if used_mode == "llm" else None,
        "model": out.get("model"),
        "request": asdict(request),
        "final_text": out["final_text"],
        "recommendation": ctx.recommendation,
        "valuations": ctx.valuations,
        "searches": ctx.searches,
        "report": ctx.report,
        "approval": ctx.approval,
        "trace": out["trace"],
        "usage": out.get("usage"),
        "errors": errors,
    }
    db.save_agent_run(ctx.run_id, used_mode, request.to_prompt(),
                      {**(ctx.recommendation or {}), "final_text": out["final_text"], "errors": errors},
                      out["trace"])
    return result


if __name__ == "__main__":
    text = " ".join(sys.argv[1:]) or "Подбери универсал до 8000 евро, дизель, автомат, не старше 2010 года"
    res = run_agent(AgentRequest(text=text, task=None if config.llm_available() else "select"))
    model = f" · {res['llm_backend']} {res['model']}" if res["mode"] == "llm" else ""
    print(f"[{res['mode']}{model}] запуск {res['run_id']}")
    for err in res["errors"]:
        print("!", err)
    print("\nВызовы инструментов:")
    for step in res["trace"]:
        if step["type"] == "tool_call":
            args = ", ".join(f"{k}={v!r}" for k, v in step["input"].items())
            print(f"  → {step['tool']}({args[:160]})")
        elif step["type"] == "tool_result" and step.get("is_error"):
            print(f"    ✗ ошибка: {str(step['content'])[:160]}")
    rec = res["recommendation"] or {}
    if rec:
        print(f"\nРекомендация: {rec.get('action')} (уверенность: {rec.get('confidence')})")
    print(f"\n{res['final_text']}")
