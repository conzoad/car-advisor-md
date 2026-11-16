"""Официальные курсы валют Национального банка Молдовы (открытый XML-API без ключа).
https://www.bnm.md/en/official_exchange_rates?get_xml=1&date=DD.MM.YYYY
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from datetime import date, timedelta
from functools import lru_cache

import requests

from car_advisor.config import HTTP_TIMEOUT

BNM_URL = "https://www.bnm.md/en/official_exchange_rates"


@lru_cache(maxsize=64)
def _rates_for(day: date) -> dict[str, float]:
    response = requests.get(BNM_URL, params={"get_xml": 1, "date": day.strftime("%d.%m.%Y")}, timeout=HTTP_TIMEOUT)
    response.raise_for_status()
    root = ET.fromstring(response.content)
    rates = {"MDL": 1.0}
    for valute in root.findall("Valute"):
        code = valute.findtext("CharCode")
        nominal = float(valute.findtext("Nominal") or 1)
        value = float(valute.findtext("Value") or 0)
        if code and value:
            rates[code] = value / nominal  # сколько леев за 1 единицу валюты
    return rates


def official_rates(day: date | None = None) -> tuple[date, dict[str, float]]:
    """Курсы на дату (или на последний рабочий день перед ней)."""
    day = day or date.today()
    for shift in range(8):
        d = day - timedelta(days=shift)
        rates = _rates_for(d)
        if "EUR" in rates:
            return d, rates
    raise RuntimeError("НБМ не вернул курс EUR за последнюю неделю")


def convert_from_eur(amount_eur: float, to_currency: str = "MDL") -> dict:
    to_currency = to_currency.upper()
    try:
        day, rates = official_rates()
    except (requests.RequestException, ET.ParseError, RuntimeError) as exc:
        return {"available": False, "error": f"API НБМ недоступен: {exc}"}
    if to_currency not in rates:
        return {"available": False, "error": f"Валюта {to_currency} отсутствует в курсах НБМ"}
    rate = rates["EUR"] / rates[to_currency]
    return {
        "available": True,
        "source": "Национальный банк Молдовы (bnm.md)",
        "date": day.isoformat(),
        "amount_eur": round(float(amount_eur), 2),
        "currency": to_currency,
        "rate": round(rate, 4),
        "amount": round(float(amount_eur) * rate, 2),
    }
