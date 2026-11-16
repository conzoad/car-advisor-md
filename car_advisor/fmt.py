"""Форматирование чисел по-русски: пробел (неразрывный) между разрядами."""

from __future__ import annotations

NBSP = " "


def num(value: float | int | None, digits: int = 0) -> str:
    if value is None:
        return "—"
    return f"{float(value):,.{digits}f}".replace(",", NBSP).replace(".", ",")


def eur(value: float | int | None) -> str:
    return "—" if value is None else f"{num(value)}{NBSP}€"


def km(value: float | int | None) -> str:
    return "—" if value is None else f"{num(value)}{NBSP}км"


def years(n: float | int) -> str:
    """«1 год», «3 года», «7 лет», «11 лет», «21 год»."""
    n = int(round(n))
    if 11 <= n % 100 <= 14:
        word = "лет"
    else:
        word = {1: "год", 2: "года", 3: "года", 4: "года"}.get(n % 10, "лет")
    return f"{n}{NBSP}{word}"
