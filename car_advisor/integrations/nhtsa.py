"""NHTSA (Национальное управление безопасности дорожного движения США) — открытые API без ключа:
  * vPIC  — справочник моделей по марке и году: https://vpic.nhtsa.dot.gov/api/
  * Recalls / Complaints — отзывные кампании и жалобы владельцев: https://api.nhtsa.gov/

Данные относятся к автомобилям американского рынка; для европейских моделей (Dacia, Skoda, Vaz…)
записей нет — это честно сообщается пользователю.
"""

from __future__ import annotations

import difflib
import re
from collections import Counter
from functools import lru_cache
from typing import Any

import requests

from car_advisor.config import HTTP_TIMEOUT

VPIC_MODELS_URL = "https://vpic.nhtsa.dot.gov/api/vehicles/GetModelsForMakeYear/make/{make}/modelyear/{year}?format=json"
PRODUCTS_URL = "https://api.nhtsa.gov/products/vehicle/models"
RECALLS_URL = "https://api.nhtsa.gov/recalls/recallsByVehicle"
COMPLAINTS_URL = "https://api.nhtsa.gov/complaints/complaintsByVehicle"

MAKE_TO_NHTSA = {"Mercedes": "mercedes-benz", "Land Rover": "land rover", "KIA": "kia", "Mini": "mini"}
MAX_MODELS = 4


def _key(name: str) -> str:
    name = re.sub(r"\b(class|klass|series)\b", "", str(name).lower())
    return re.sub(r"[^0-9a-z]", "", name)


@lru_cache(maxsize=512)
def nhtsa_models(make: str, year: int) -> tuple[str, ...]:
    """Названия моделей из справочника vPIC и из баз отзывов/жалоб (там названия с модификацией: E350, RX350)."""
    names: set[str] = set()
    response = requests.get(VPIC_MODELS_URL.format(make=requests.utils.quote(make), year=year), timeout=HTTP_TIMEOUT)
    response.raise_for_status()
    names.update(r["Model_Name"] for r in response.json().get("Results", []))
    for issue_type in ("r", "c"):
        response = requests.get(PRODUCTS_URL, params={"modelYear": year, "make": make, "issueType": issue_type},
                                timeout=HTTP_TIMEOUT)
        if response.ok:
            names.update(r["model"] for r in response.json().get("results", []))
    return tuple(sorted(names))


def match_models(model: str, candidates: tuple[str, ...]) -> list[str]:
    """Сопоставляет название модели из датасета 999.md с названиями NHTSA:
    точное совпадение → семейство «буква/цифра + 2–3 цифры» (E Class → E350, 5 Series → 528i)
    → префикс (Land Cruiser Prado → Land Cruiser, RX Series → RX350) → нечёткое совпадение."""
    key = _key(model)
    if not key or not candidates:
        return []
    keyed: dict[str, str] = {}
    for c in candidates:
        keyed.setdefault(_key(c), c)
    matched = [c for k, c in keyed.items() if k == key]
    if len(key) == 1:
        matched += [c for k, c in keyed.items() if re.fullmatch(rf"{key}\d{{2,3}}[a-z]*", k)]
    else:
        matched += sorted((c for k, c in keyed.items()
                           if len(k) >= 2 and k != key and (key.startswith(k) or k.startswith(key))), key=len)
    if not matched:
        close = difflib.get_close_matches(key, list(keyed), n=1, cutoff=0.8)
        matched = [keyed[close[0]]] if close else []
    return list(dict.fromkeys(matched))[:MAX_MODELS]


@lru_cache(maxsize=512)
def _fetch(url: str, make: str, model: str, year: int) -> dict[str, Any]:
    response = requests.get(url, params={"make": make, "model": model, "modelYear": year}, timeout=HTTP_TIMEOUT)
    if response.status_code == 400:  # NHTSA отвечает 400, если по сочетанию ничего нет
        return {"results": []}
    response.raise_for_status()
    return response.json()


def check_recalls(make: str, model: str, year: int) -> dict[str, Any]:
    """Отзывные кампании и жалобы владельцев для марки/модели/года (данные рынка США)."""
    nhtsa_make = MAKE_TO_NHTSA.get(make, make.lower())
    try:
        candidates = nhtsa_models(nhtsa_make, int(year))
    except requests.RequestException as exc:
        return {"available": False, "error": f"NHTSA vPIC недоступен: {exc}"}
    matched = match_models(model, candidates)
    base = {"source": "NHTSA (США)", "make": make, "model": model, "year": int(year), "nhtsa_models": matched}
    if not matched:
        return {**base, "available": True, "found": False, "recalls_count": 0, "complaints_count": 0,
                "note": "Модель не найдена в базе NHTSA — вероятно, не продавалась на рынке США. "
                        "Отсутствие данных не означает отсутствие проблем."}

    recalls: dict[str, dict[str, Any]] = {}
    complaints_components: Counter[str] = Counter()
    complaints = 0
    try:
        for m in matched:
            for r in _fetch(RECALLS_URL, nhtsa_make, m, int(year)).get("results", []):
                recalls.setdefault(r.get("NHTSACampaignNumber", ""), r)
            data = _fetch(COMPLAINTS_URL, nhtsa_make, m, int(year))
            items = data.get("results", [])
            complaints += len(items)
            for c in items:
                for comp in str(c.get("components", "")).split(","):
                    if comp.strip():
                        complaints_components[comp.strip()] += 1
    except requests.RequestException as exc:
        return {**base, "available": False, "error": f"NHTSA API недоступен: {exc}"}

    top_recalls = [{
        "campaign": number,
        "date": r.get("ReportReceivedDate"),
        "component": r.get("Component"),
        "summary": (r.get("Summary") or "")[:300],
        "remedy": (r.get("Remedy") or "")[:200],
    } for number, r in list(recalls.items())[:5]]
    return {
        **base, "available": True, "found": True,
        "recalls_count": len(recalls),
        "complaints_count": complaints,
        "top_complaint_components": [c for c, _ in complaints_components.most_common(3)],
        "recalls": top_recalls,
    }
