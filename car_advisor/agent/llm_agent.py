"""LLM-агент на Claude или локальной модели: модель сама планирует, какие инструменты вызвать, анализирует
результаты ML-модели и формирует рекомендацию. Цикл «запрос → tool_use → выполнение → результат → …»
ведёт tool runner из Anthropic SDK (локальная модель — через Anthropic-совместимый API llama-server);
каждый шаг записывается в трассировку для прозрачности."""

from __future__ import annotations

import json
from typing import Any

import anthropic

from car_advisor import config
from car_advisor.agent.prompts import SYSTEM_PROMPT
from car_advisor.agent.tools import ToolBox, claude_tools


def _parse(content: Any) -> Any:
    if isinstance(content, str):
        try:
            return json.loads(content)
        except ValueError:
            return content
    return content


def _default_client(backend: str) -> anthropic.Anthropic:
    if backend == "local":
        # один повтор: если ПК с моделью выключен, быстрее перейти в офлайн-режим
        return anthropic.Anthropic(base_url=config.LOCAL_LLM_URL, api_key=config.LOCAL_LLM_API_KEY or "local",
                                   max_retries=1)
    return anthropic.Anthropic()


def _request_options(backend: str) -> dict[str, Any]:
    if backend == "local":
        # llama-server понимает Messages API, но не серверные функции Claude (effort, fallbacks);
        # размышления модели включаются при запуске сервера
        return {"model": config.LOCAL_LLM_MODEL}
    return {
        "model": config.ANTHROPIC_MODEL,
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": config.AGENT_EFFORT},
        # при отказе классификатора запрос автоматически повторит рекомендованная резервная модель
        "betas": ["server-side-fallback-2026-07-01"],
        "fallbacks": "default",
    }


def run_llm_agent(request_text: str, toolbox: ToolBox, client: anthropic.Anthropic | None = None,
                  backend: str | None = None) -> dict[str, Any]:
    backend = backend or config.llm_backend() or "claude"
    client = client or _default_client(backend)
    runner = client.beta.messages.tool_runner(
        max_tokens=16000,
        system=SYSTEM_PROMPT,
        tools=claude_tools(toolbox),
        messages=[{"role": "user", "content": request_text}],
        max_iterations=config.AGENT_MAX_ITERATIONS,
        **_request_options(backend),
    )

    trace: list[dict[str, Any]] = []
    usage = {"input_tokens": 0, "output_tokens": 0, "api_calls": 0}
    final_message = None
    for message in runner:
        final_message = message
        usage["api_calls"] += 1
        usage["input_tokens"] += message.usage.input_tokens or 0
        usage["output_tokens"] += message.usage.output_tokens or 0
        if message.stop_reason == "refusal":
            trace.append({"type": "refusal", "text": "Модель отказалась выполнять запрос."})
            break
        for block in message.content:
            if block.type == "text" and block.text.strip():
                trace.append({"type": "text", "text": block.text})
            elif block.type == "tool_use":
                trace.append({"type": "tool_call", "id": block.id, "tool": block.name, "input": block.input})
            elif block.type == "fallback":
                trace.append({"type": "fallback", "text": "Запрос продолжен резервной моделью."})
        if message.stop_reason == "tool_use":
            response = runner.generate_tool_call_response()  # выполняет инструменты (результат кэшируется в runner)
            for result in (response or {}).get("content", []):
                trace.append({"type": "tool_result", "id": result["tool_use_id"],
                              "content": _parse(result["content"]), "is_error": bool(result.get("is_error"))})

    final_text = ""
    if final_message is not None and final_message.stop_reason != "refusal":
        final_text = "\n".join(b.text for b in final_message.content if b.type == "text").strip()
    return {
        "final_text": final_text,
        "trace": trace,
        "usage": usage,
        "model": getattr(final_message, "model", _request_options(backend)["model"]),
        "stop_reason": getattr(final_message, "stop_reason", None),
    }
