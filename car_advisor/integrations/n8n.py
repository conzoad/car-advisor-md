"""Отправка заявок в n8n (webhook → согласование менеджером → Google Sheets / email)."""

from __future__ import annotations

from typing import Any

import requests

from car_advisor import config


def n8n_enabled() -> bool:
    return bool(config.N8N_WEBHOOK_URL)


def send_to_n8n(payload: dict[str, Any], url: str | None = None) -> dict[str, Any]:
    url = url or config.N8N_WEBHOOK_URL
    if not url:
        return {"sent": False, "reason": "N8N_WEBHOOK_URL не задан — заявка ждёт решения в приложении"}
    try:
        response = requests.post(url, json=payload, timeout=config.HTTP_TIMEOUT)
        response.raise_for_status()
    except requests.RequestException as exc:
        return {"sent": False, "reason": f"n8n недоступен: {exc}"}
    try:
        body = response.json()
    except ValueError:
        body = {"text": response.text[:500]}
    return {"sent": True, "status_code": response.status_code, "response": body}


def internal_resume_url(resume_url: str) -> str:
    """n8n строит ссылку продолжения от своего публичного адреса (WEBHOOK_URL, например localhost);
    из контейнера приложения n8n доступен по внутреннему адресу — подменяем схему и хост."""
    if not config.N8N_INTERNAL_BASE_URL:
        return resume_url
    from urllib.parse import urlsplit, urlunsplit
    base, parts = urlsplit(config.N8N_INTERNAL_BASE_URL), urlsplit(resume_url)
    return urlunsplit((base.scheme, base.netloc, parts.path, parts.query, parts.fragment))
