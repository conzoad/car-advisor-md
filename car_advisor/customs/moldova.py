"""Ориентировочный расчёт растаможки легкового автомобиля (позиция 8703) при ввозе в Республику Молдова.

Режим, действующий в 2026 году для физических лиц (ввоз для личного пользования):
  * акциз = ставка (лей/см³) × объём двигателя; ставка зависит от топлива, объёма и возраста авто
    (Налоговый кодекс, Титул IV, Приложение 1). Гибрид −25%, plug-in гибрид −50%, электромобиль — 0;
  * дополнительный акциз 2–10% таможенной стоимости для автомобилей дороже 600 000 лей;
  * сбор за таможенные процедуры 0,4% таможенной стоимости, но не более 1 800 €;
  * НДС 20% для физлиц не взимается: переход на НДС был запланирован с 01.01.2026, но в декабре 2025
    парламент отложил его. Для юрлиц (коммерческий ввоз) НДС 20% учитывается;
  * ввозная пошлина 0% — для товаров происхождения ЕС (соглашение DCFTA).

Ставки сверены 24.09.2026 по нескольким источникам (см. SOURCES). Официальный текст кодекса
(legis.md) недоступен для автоматической загрузки, поэтому результат — ориентир: таможенную стоимость
определяет таможня, а ставки могут измениться (поправки к Титулу IV одобрены Правительством в 2026 г.).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Literal

RULES_VERIFIED_ON = "2026-09-24"
SOURCES = [
    "https://rapidasig.md/ru/poleznaja-informacija/rastamozhka",
    "https://www.devamare.md/rastamozhka.html",
    "https://totalasig.md/blog/ghid-complet-devamare-auto-moldova-2026/",
    "https://customs.gov.md",
]

AGE_BRACKETS = ["0–2", "3–4", "5–6", "7", "8", "9", "10", "11", "12", "13", "14", "15", "16", "17", "18", "19", "20+"]

# Ставки акциза, лей за 1 см³. Строки дизеля совпадают со строками бензина большего объёма.
# В опубликованных таблицах найдены опечатки (31,68; 68,90; 45,79) — исправлены по закономерности ставок:
# +0,44 и +0,23 на первых шагах, затем ×1,1 (7–9 лет), ×1,2 (10), ×1,3 (11) и +5 лей за каждый год с 12 лет.
_P1000 = [9.56, 10.00, 10.23, 11.25, 12.38, 13.62, 16.34, 21.24, 26.24, 31.24, 36.24, 41.24, 46.24, 51.24, 56.24, 61.24, 66.24]
_P1500 = [12.23, 12.67, 12.90, 14.19, 15.61, 17.17, 20.60, 26.79, 31.79, 36.79, 41.79, 46.79, 51.79, 56.79, 61.79, 66.79, 71.79]
_P2000 = [18.90, 19.34, 19.57, 21.53, 23.68, 26.05, 31.26, 40.63, 45.63, 50.63, 55.63, 60.63, 65.63, 70.63, 75.63, 80.63, 85.63]
_P3000 = [31.14, 31.58, 31.81, 34.99, 38.49, 42.34, 50.81, 66.05, 71.05, 76.05, 81.05, 86.05, 91.05, 96.05, 101.05, 106.05, 111.05]
_PMAX = [55.60, 56.04, 56.27, 61.90, 68.09, 74.90, 89.87, 116.84, 121.84, 126.84, 131.84, 136.84, 141.84, 146.84, 151.84, 156.84, 161.84]

EXCISE_RATES: dict[str, list[tuple[float, list[float]]]] = {
    # (верхняя граница объёма, см³ включительно; ставки по возрастным группам)
    "petrol": [(1000, _P1000), (1500, _P1500), (2000, _P2000), (3000, _P3000), (float("inf"), _PMAX)],
    "diesel": [(1500, _P1500), (2500, _P3000), (float("inf"), _PMAX)],
}
HYBRID_REDUCTION = {"hybrid": 0.25, "plugin_hybrid": 0.50, "mild_hybrid": 0.0}
LUXURY_BRACKETS = [  # (нижняя граница таможенной стоимости, лей; доля)
    (1_800_000, 0.10), (1_600_000, 0.09), (1_400_000, 0.08), (1_200_000, 0.07), (1_000_000, 0.06),
    (900_000, 0.05), (800_000, 0.04), (700_000, 0.03), (600_000, 0.02),
]
PROCEDURE_FEE_RATE, PROCEDURE_FEE_CAP_EUR = 0.004, 1800.0
VAT_RATE = 0.20

FuelGroup = Literal["petrol", "diesel", "hybrid", "plugin_hybrid", "mild_hybrid", "electric"]
ImporterType = Literal["individual", "company"]


@dataclass
class CustomsResult:
    customs_value_eur: float
    customs_value_mdl: float
    age_years: int
    age_bracket: str
    excise_rate_mdl_per_cc: float
    excise_mdl: float
    luxury_excise_mdl: float
    procedure_fee_mdl: float
    vat_mdl: float
    total_mdl: float
    total_eur: float
    eur_mdl_rate: float
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def age_bracket_index(age: int) -> int:
    if age <= 2:
        return 0
    if age <= 4:
        return 1
    if age <= 6:
        return 2
    return min(age - 4, len(AGE_BRACKETS) - 1)  # 7 лет → 3, …, 19 лет → 15, 20+ → 16


def excise_rate(fuel: FuelGroup, engine_cc: float, age: int) -> float:
    """Ставка акциза (лей/см³) с учётом скидки для гибридов. Электромобиль — 0."""
    if fuel == "electric":
        return 0.0
    table = EXCISE_RATES["diesel" if fuel == "diesel" else "petrol"]
    rates = next(r for upper, r in table if engine_cc <= upper)
    return rates[age_bracket_index(age)] * (1 - HYBRID_REDUCTION.get(fuel, 0.0))


def calculate(fuel: FuelGroup, engine_cc: float, production_year: int, customs_value_eur: float,
              eur_mdl_rate: float, importer: ImporterType = "individual",
              import_year: int | None = None) -> CustomsResult:
    """Платежи при растаможке в Молдове (ориентир). customs_value_eur — цена покупки (таможенная стоимость)."""
    import_year = import_year or date.today().year
    age = max(int(import_year) - int(production_year), 0)
    value_mdl = customs_value_eur * eur_mdl_rate
    notes: list[str] = []

    rate = excise_rate(fuel, engine_cc, age)
    excise = rate * engine_cc
    if fuel == "electric":
        notes.append("Электромобиль: акциз при ввозе не уплачивается.")
    elif fuel in HYBRID_REDUCTION and HYBRID_REDUCTION[fuel]:
        notes.append(f"Гибрид: ставка акциза снижена на {HYBRID_REDUCTION[fuel]:.0%}.")

    luxury_rate = next((share for lower, share in LUXURY_BRACKETS if value_mdl >= lower), 0.0)
    luxury = value_mdl * luxury_rate
    if luxury_rate:
        notes.append(f"Стоимость выше 600 000 лей: дополнительный акциз {luxury_rate:.0%} таможенной стоимости.")

    fee = min(value_mdl * PROCEDURE_FEE_RATE, PROCEDURE_FEE_CAP_EUR * eur_mdl_rate)
    vat = VAT_RATE * (value_mdl + excise + luxury) if importer == "company" else 0.0
    if importer == "company":
        notes.append("Юрлицо: НДС 20% от (таможенная стоимость + акцизы).")
    if age >= 30:
        notes.append("Автомобилю 30+ лет: при статусе ретро-автомобиля действует фиксированный акциз.")

    total = excise + luxury + fee + vat
    return CustomsResult(
        customs_value_eur=round(customs_value_eur, 2), customs_value_mdl=round(value_mdl, 2), age_years=age,
        age_bracket=AGE_BRACKETS[age_bracket_index(age)], excise_rate_mdl_per_cc=round(rate, 4),
        excise_mdl=round(excise, 2), luxury_excise_mdl=round(luxury, 2), procedure_fee_mdl=round(fee, 2),
        vat_mdl=round(vat, 2), total_mdl=round(total, 2), total_eur=round(total / eur_mdl_rate, 2),
        eur_mdl_rate=eur_mdl_rate, notes=notes,
    )


def calculate_frame(fuel, engine_cc, production_year, customs_value_eur, eur_mdl_rate: float,
                    importer: ImporterType = "individual", import_year: int | None = None):
    """Векторный расчёт итоговой суммы растаможки (лей) для таблицы объявлений."""
    import numpy as np

    import_year = import_year or date.today().year
    fuel = np.asarray(fuel, dtype=object)
    cc = np.asarray(engine_cc, dtype=float)
    age = np.clip(import_year - np.asarray(production_year, dtype=float), 0, None)
    idx = np.select([age <= 2, age <= 4, age <= 6], [0, 1, 2], default=np.minimum(age - 4, len(AGE_BRACKETS) - 1)).astype(int)
    value_mdl = np.asarray(customs_value_eur, dtype=float) * eur_mdl_rate

    rate = np.zeros(len(cc))
    for group in ("petrol", "diesel"):
        mask_group = (fuel == "diesel") if group == "diesel" else (fuel != "diesel") & (fuel != "electric")
        lower = 0.0
        for upper, rates in EXCISE_RATES[group]:
            m = mask_group & (cc > lower) & (cc <= upper)
            rate[m] = np.asarray(rates)[idx[m]]
            lower = upper
    for group, reduction in HYBRID_REDUCTION.items():
        rate[fuel == group] *= 1 - reduction
    excise = rate * cc
    luxury_rate = np.zeros(len(cc))
    for lower, share in sorted(LUXURY_BRACKETS):
        luxury_rate[value_mdl >= lower] = share
    luxury = value_mdl * luxury_rate
    fee = np.minimum(value_mdl * PROCEDURE_FEE_RATE, PROCEDURE_FEE_CAP_EUR * eur_mdl_rate)
    vat = VAT_RATE * (value_mdl + excise + luxury) if importer == "company" else 0.0
    return excise + luxury + fee + vat
