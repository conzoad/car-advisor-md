"""Оценка рыночной цены новых автомобилей: предсказание, интервал, вердикт по цене продавца, объяснение.

Запуск (пакетная оценка CSV):
    python -m car_advisor.ml.predict data/new/new_listings_holdout.csv -o predictions.csv
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from car_advisor import config, fmt
from car_advisor.ml.explain import PriceExplainer, describe_factor
from car_advisor.ml.features import INPUT_COLUMNS

VERDICTS: dict[str, dict[str, str]] = {
    "suspiciously_cheap": {"label": "Подозрительно дёшево", "icon": "⚠️", "status": "critical",
                           "hint": "Цена ниже 95% похожих предложений: проверьте документы, VIN и техническое состояние."},
    "below_market": {"label": "Ниже рынка — выгодно", "icon": "✅", "status": "good",
                     "hint": "Цена ниже, чем у большинства похожих автомобилей."},
    "fair": {"label": "Рыночная цена", "icon": "⚖️", "status": "neutral",
             "hint": "Цена в пределах типичного разброса рынка."},
    "above_market": {"label": "Выше рынка", "icon": "🔺", "status": "warning",
                     "hint": "Цена выше типичной — есть пространство для торга."},
    "overpriced": {"label": "Сильно завышена", "icon": "⛔", "status": "serious",
                   "hint": "Цена выше 95% похожих предложений."},
}

MAKE_ALIASES = {
    "mercedes-benz": "Mercedes", "mercedes benz": "Mercedes", "merc": "Mercedes", "vw": "Volkswagen",
    "lada": "Vaz", "ваз": "Vaz", "chevy": "Chevrolet", "land-rover": "Land Rover", "range rover": "Land Rover",
    "kia": "KIA", "citroën": "Citroen", "škoda": "Skoda",
}


def _norm(text: str) -> str:
    return re.sub(r"[^0-9a-zа-я]", "", str(text).lower())


def price_intervals(pred: np.ndarray, intervals: dict[str, Any]) -> dict[str, np.ndarray]:
    """Интервалы 50% и 90% из квантилей out-of-fold остатков log(цены) в своём ценовом сегменте."""
    pred = np.asarray(pred, dtype=float)
    edges = np.asarray(intervals["bin_edges"][1:-1])
    idx = np.searchsorted(edges, pred)
    q = pd.DataFrame(intervals["quantiles"]).iloc[idx]
    return {
        "low90": pred * np.exp(q["q05"].to_numpy()),
        "low50": pred * np.exp(q["q25"].to_numpy()),
        "high50": pred * np.exp(q["q75"].to_numpy()),
        "high90": pred * np.exp(q["q95"].to_numpy()),
    }


def deal_score(pred: np.ndarray, asking: np.ndarray, intervals: dict[str, Any]) -> np.ndarray:
    """Нормированная выгода: ln(справедливая / цена продавца) в единицах типичного разброса цен
    своего ценового сегмента (σ ≈ межквартильный размах остатков / 1.349). Скидка 20% на точно
    оцениваемый автомобиль значит больше, чем 40% в самом «шумном» дешёвом сегменте."""
    pred, asking = np.asarray(pred, dtype=float), np.asarray(asking, dtype=float)
    edges = np.asarray(intervals["bin_edges"][1:-1])
    q = pd.DataFrame(intervals["quantiles"]).iloc[np.searchsorted(edges, pred)]
    sigma = (q["q75"].to_numpy() - q["q25"].to_numpy()) / 1.349
    return np.log(pred / asking) / sigma


def classify_deal(asking: np.ndarray, bounds: dict[str, np.ndarray]) -> np.ndarray:
    asking = np.asarray(asking, dtype=float)
    return np.select(
        [asking < bounds["low90"], asking < bounds["low50"], asking <= bounds["high50"], asking <= bounds["high90"]],
        ["suspiciously_cheap", "below_market", "fair", "above_market"],
        default="overpriced",
    )


class PricePredictor:
    def __init__(self, model_path: Path = config.MODEL_PATH, card_path: Path = config.MODEL_CARD_PATH):
        if not Path(model_path).exists():
            raise FileNotFoundError(f"Нет обученной модели {model_path}. Выполните: python -m car_advisor.ml.train")
        self.model = joblib.load(model_path)
        self.card: dict[str, Any] = json.loads(Path(card_path).read_text(encoding="utf-8"))
        self.version: str = self.card["version"]
        self.categories: dict[str, Any] = self.card["categories"]
        self._explainer: PriceExplainer | None = None

    @property
    def explainer(self) -> PriceExplainer:
        if self._explainer is None:
            background = None
            if self.card["model_name"] == "ridge":
                from car_advisor.data.database import read_table
                background = read_table("listings").sample(2000, random_state=config.RANDOM_STATE)
            self._explainer = PriceExplainer(self.model, background=background)
        return self._explainer

    # ---------- нормализация ввода ----------

    def normalize_car(self, car: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
        """Приводит марку/модель к написанию из датасета (регистр, дефисы, пробелы, опечатки)
        и проверяет диапазоны. Возвращает (авто, предупреждения)."""
        car = dict(car)
        warnings: list[str] = []
        makes = self.categories["make"]
        raw_make = str(car.get("make", "")).strip()
        make = MAKE_ALIASES.get(raw_make.lower()) or next((m for m in makes if _norm(m) == _norm(raw_make)), None)
        if make is None:
            close = difflib.get_close_matches(raw_make, makes, n=1, cutoff=0.7)
            make = close[0] if close else raw_make
            if close:
                warnings.append(f"Марка «{raw_make}» распознана как «{make}».")
            else:
                warnings.append(f"Марка «{raw_make}» не встречается в данных — оценка будет менее точной.")
        car["make"] = make

        models = self.categories["models_by_make"].get(make, [])
        raw_model = str(car.get("model", "")).strip()
        by_key = {_norm(m): m for m in models}
        model = by_key.get(_norm(raw_model))
        if model is None and models:
            close = difflib.get_close_matches(_norm(raw_model), list(by_key), n=1, cutoff=0.75)
            if close:
                model = by_key[close[0]]
                warnings.append(f"Модель «{raw_model}» распознана как «{model}».")
        if model is None:
            model = raw_model
            warnings.append(f"Модель «{make} {raw_model}» не встречается в данных — оценка опирается на марку и "
                            f"общие характеристики, точность ниже.")
        car["model"] = model

        for field in ("style", "fuel_type", "transmission"):
            allowed = self.categories[field]
            value = car.get(field)
            match = next((a for a in allowed if _norm(a) == _norm(value)), None)
            if match is None:
                raise ValueError(f"Недопустимое значение {field}={value!r}. Допустимо: {allowed}")
            car[field] = match

        listing_year = int(car.get("listing_year") or config.SNAPSHOT_YEAR)
        car["listing_year"] = listing_year
        year = int(car["year"])
        age = listing_year - year
        age_max = self.card["numeric_ranges"]["age"][1]
        if year > listing_year:
            raise ValueError(f"Год выпуска {year} позже года объявления {listing_year}")
        if age > age_max:
            warnings.append(f"Автомобилю {age} лет — старше, чем авто в обучающих данных (до {age_max} лет).")
        dist_hi = self.card["numeric_ranges"]["distance_km"][1]
        if float(car["distance_km"]) > dist_hi:
            warnings.append(f"Пробег {fmt.km(car['distance_km'])} — редкое значение (99-й перцентиль "
                            f"{fmt.km(dist_hi)}), оценка менее надёжна.")
        return car, warnings

    # ---------- предсказание ----------

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.model.predict(df[INPUT_COLUMNS + (["listing_year"] if "listing_year" in df else [])]))

    def valuate_frame(self, df: pd.DataFrame, asking_col: str | None = "price_eur") -> pd.DataFrame:
        """Пакетная оценка: справедливая цена, интервалы и (если есть цена продавца) вердикт."""
        out = df.copy()
        pred = self.predict(df)
        bounds = price_intervals(pred, self.card["intervals"])
        out["fair_price_eur"] = pred.round(0)
        out["price_low50"], out["price_high50"] = bounds["low50"].round(0), bounds["high50"].round(0)
        out["price_low90"], out["price_high90"] = bounds["low90"].round(0), bounds["high90"].round(0)
        if asking_col and asking_col in df:
            asking = df[asking_col].astype(float).to_numpy()
            out["deal_pct"] = ((pred - asking) / pred).round(4)
            out["deal_score"] = deal_score(pred, asking, self.card["intervals"]).round(3)
            out["verdict"] = classify_deal(asking, bounds)
        return out

    def valuate(self, car: dict[str, Any], asking_price: float | None = None, explain: bool = True,
                top_k: int = 6) -> dict[str, Any]:
        """Полная оценка одного автомобиля для веб-приложения, API и AI-агента."""
        car, warnings = self.normalize_car(car)
        row = pd.DataFrame([{**{c: car[c] for c in INPUT_COLUMNS}, "listing_year": car["listing_year"]}])
        pred = float(self.predict(row)[0])
        bounds = {k: float(v[0]) for k, v in price_intervals(np.array([pred]), self.card["intervals"]).items()}
        result: dict[str, Any] = {
            "car": {c: car[c] for c in [*INPUT_COLUMNS, "listing_year"]},
            "fair_price_eur": round(pred),
            "range50_eur": [round(bounds["low50"]), round(bounds["high50"])],
            "range90_eur": [round(bounds["low90"]), round(bounds["high90"])],
            "model_version": self.version,
            "warnings": warnings,
        }
        if asking_price is not None:
            verdict = str(classify_deal(np.array([asking_price]), {k: np.array([v]) for k, v in bounds.items()})[0])
            result.update(
                asking_price_eur=round(float(asking_price)),
                deal_pct=round((pred - asking_price) / pred, 4),
                deal_score=round(float(deal_score([pred], [asking_price], self.card["intervals"])[0]), 2),
                verdict=verdict,
                verdict_label=VERDICTS[verdict]["label"],
                verdict_hint=VERDICTS[verdict]["hint"],
            )
        if explain:
            exp = self.explainer.explain(row, top_k=top_k)[0]
            result["explanation"] = {
                "base_price_eur": round(exp["base_price"]),
                "factors": exp["factors"],
                "text": [describe_factor(f) for f in exp["factors"] if f["feature"] != "other"],
            }
        return result


@lru_cache(maxsize=1)
def get_predictor() -> PricePredictor:
    return PricePredictor()


def main() -> None:
    parser = argparse.ArgumentParser(description="Пакетная оценка объявлений из CSV")
    parser.add_argument("csv", type=Path)
    parser.add_argument("-o", "--output", type=Path, default=Path("predictions.csv"))
    args = parser.parse_args()
    df = pd.read_csv(args.csv)
    out = get_predictor().valuate_frame(df, asking_col="price_eur" if "price_eur" in df else None)
    out.to_csv(args.output, index=False)
    print(f"Оценено {len(out):,} объявлений → {args.output}")
    if "verdict" in out:
        print(out["verdict"].value_counts().rename(lambda v: VERDICTS[v]["label"]).to_string())


if __name__ == "__main__":
    main()
