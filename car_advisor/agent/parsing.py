"""Разбор запроса на подбор автомобиля из свободного русского текста (для офлайн-режима агента).
В LLM-режиме текст понимает сама модель; здесь — простые правила на ключевых словах."""

from __future__ import annotations

import re
from typing import Any

FUEL_WORDS = {
    r"plug-?in|подключаем|заряжаем": "Plug-in Hybrid",
    r"дизел": "Diesel",
    r"бензин": "Petrol",
    r"гибрид": "Hybrid",
    r"электр": "Electric",
    r"\bгаз|метан|пропан": "Metan/Propan",
}
STYLE_WORDS = {
    r"седан": ["Sedan"], r"универсал": ["Universal"], r"х[еэ]тчб[еэ]к": ["Hatchback"],
    r"кроссовер": ["Crossover"], r"внедорожник|джип|\bsuv\b": ["SUV"], r"минив[эе]н": ["Minivan"],
    r"купе": ["Coupe"], r"кабриолет": ["Cabriolet"], r"пикап": ["Pickup"],
    r"семейн": ["Universal", "Minivan", "Crossover"],
}
MAKE_WORDS = {
    r"мерседес|mercedes": "Mercedes", r"фольксваген|volkswagen|\bvw\b": "Volkswagen", r"тойот|toyota": "Toyota",
    r"\bбмв\b|\bbmw\b": "BMW", r"ауди|\baudi\b": "Audi", r"шкод|skoda": "Skoda", r"рено|renault": "Renault",
    r"опел|opel": "Opel", r"форд|\bford\b": "Ford", r"ниссан|nissan": "Nissan", r"х[ею]ндай|хюндай|hyundai": "Hyundai",
    r"\bкиа\b|\bkia\b": "KIA", r"мазд|mazda": "Mazda", r"хонд|honda": "Honda", r"лексус|lexus": "Lexus",
    r"вольво|volvo": "Volvo", r"дачи|dacia": "Dacia", r"пежо|peugeot": "Peugeot", r"ситро[её]н|citroen": "Citroen",
    r"митсубиси|мицубиси|mitsubishi": "Mitsubishi", r"субару|subaru": "Subaru", r"шевроле|chevrolet": "Chevrolet",
}


def _number(text: str) -> float:
    return float(re.sub(r"[\s ]", "", text).replace(",", "."))


def parse_preferences(text: str) -> dict[str, Any]:
    """«Нужен семейный универсал до 8 тыс. евро, дизель, автомат, не старше 2012» → фильтры поиска."""
    t = text.lower()
    prefs: dict[str, Any] = {}

    budget = re.search(r"(?:до|не дороже|бюджет\w*|максимум|max)\s*(\d[\d\s ]*(?:[.,]\d+)?)\s*"
                       r"(тыс\.?|тысяч\w*|k|к)?\s*(€|евро|eur\w*|лей|леев|mdl)?", t)
    if budget:
        value = _number(budget.group(1)) * (1000 if budget.group(2) else 1)
        if budget.group(3) and budget.group(3).startswith(("лей", "леев", "mdl")):
            prefs["budget_max_mdl"] = value
        else:
            prefs["budget_max_eur"] = value

    year = (re.search(r"(?:не старше|от|с|после)\s*((?:19|20)\d\d)", t)
            or re.search(r"((?:19|20)\d\d)\s*(?:г\.?|года?)?\s*(?:и новее|и моложе|\+)", t))
    if year:
        prefs["year_min"] = int(year.group(1))

    mileage = re.search(r"пробег\w*\s*(?:до|не более|меньше|не больше)\s*(\d[\d\s ]*)\s*(тыс\.?|тысяч\w*|k|к)?", t)
    if mileage:
        prefs["max_distance_km"] = _number(mileage.group(1)) * (1000 if mileage.group(2) else 1)

    fuels = [fuel for pattern, fuel in FUEL_WORDS.items() if re.search(pattern, t)]
    if "Plug-in Hybrid" in fuels and "Hybrid" in fuels:
        fuels.remove("Hybrid")
    if fuels:
        prefs["fuel_types"] = fuels

    if re.search(r"автомат|акпп|automatic", t):
        prefs["transmission"] = "Automatic"
    elif re.search(r"механ|мкпп|manual", t):
        prefs["transmission"] = "Manual"

    styles: list[str] = []
    for pattern, values in STYLE_WORDS.items():
        if re.search(pattern, t):
            styles += [v for v in values if v not in styles]
    if styles:
        prefs["body_styles"] = styles

    makes = [make for pattern, make in MAKE_WORDS.items() if re.search(pattern, t)]
    if makes:
        prefs["makes"] = makes
    return prefs
