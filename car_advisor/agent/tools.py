"""Инструменты AI-агента. Каждый инструмент — обычный метод Python, возвращающий dict:
LLM-агент (Claude) вызывает их через tool use, офлайн-агент — напрямую, в том же порядке рассуждений.

Инструменты:
  search_listings          — БД объявлений + оценки ML-модели (подбор, альтернативы)
  estimate_price           — ML-модель: справедливая цена, интервал, вердикт, SHAP-объяснение
  get_market_stats         — БД: статистика рынка по марке/модели (цены, пробег, ликвидность)
  check_recalls            — внешний API NHTSA: отзывные кампании и жалобы
  convert_currency         — внешний API Нацбанка Молдовы: курс EUR → MDL/USD/RON/UAH
  create_report            — генерация HTML-отчёта по результатам анализа
  request_manager_approval — RPA: заявка в n8n на согласование менеджером (human-in-the-loop)
  submit_recommendation    — фиксация итогового решения агента в структурированном виде
"""

from __future__ import annotations

import functools
import json
import re
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from car_advisor import config, fmt
from car_advisor.data import database as db
from car_advisor.integrations import bnm, n8n, nhtsa
from car_advisor.ml.predict import VERDICTS, get_predictor

Fuel = Literal["Diesel", "Petrol", "Metan/Propan", "Hybrid", "Plug-in Hybrid", "Electric"]
Transmission = Literal["Manual", "Automatic"]
BodyStyle = Literal["Sedan", "Universal", "Hatchback", "Crossover", "SUV", "Minivan", "Coupe",
                    "Microvan", "Combi", "Pickup", "Cabriolet", "Roadster"]
Action = Literal["BUY", "NEGOTIATE", "VERIFY", "AVOID", "CONSIDER_ALTERNATIVES"]

ACTIONS: dict[str, str] = {
    "BUY": "Покупать",
    "NEGOTIATE": "Торговаться",
    "VERIFY": "Проверить перед сделкой",
    "AVOID": "Отказаться",
    "CONSIDER_ALTERNATIVES": "Рассмотреть альтернативы",
}
LISTING_FIELDS = ["id", "make", "model", "year", "style", "distance_km", "engine_cc", "fuel_type", "transmission",
                  "price_eur", "fair_price_eur", "deal_pct", "deal_score", "verdict"]


@dataclass
class AgentContext:
    """Артефакты одного запуска агента — из них собираются отчёт и заявка на согласование."""
    run_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    valuations: list[dict[str, Any]] = field(default_factory=list)
    searches: list[dict[str, Any]] = field(default_factory=list)
    market_stats: list[dict[str, Any]] = field(default_factory=list)
    recalls: list[dict[str, Any]] = field(default_factory=list)
    currency: list[dict[str, Any]] = field(default_factory=list)
    recommendation: dict[str, Any] | None = None
    report: dict[str, Any] | None = None
    approval: dict[str, Any] | None = None
    # email, которые пользователь действительно указал (поле формы или текст запроса); None — без ограничений
    known_emails: set[str] | None = None


EMAIL_RE = re.compile(r"[^@\s,;<>()\"']+@[^@\s,;<>()\"']+\.[A-Za-z]{2,}")
LOW_MILEAGE_KM_PER_YEAR = 3_000  # меньше — вероятна опечатка в объявлении или скрученный пробег


def suspicious_mileage(year: int, distance_km: float | None, listing_year: int | None = None) -> str | None:
    """Пробег, подозрительно малый для возраста авто (правило качества отсекает только < 1000 км)."""
    age = (listing_year or config.SNAPSHOT_YEAR) - int(year)
    if age < 3 or distance_km is None or distance_km / age >= LOW_MILEAGE_KM_PER_YEAR:
        return None
    return (f"Подозрительно малый пробег: {fmt.km(distance_km)} за {age} лет (≈{fmt.km(distance_km / age)} в год) — "
            "возможна ошибка в объявлении или скрученный пробег; сверить по истории обслуживания и VIN")


def _clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and np.isnan(value):
        return None
    return value


class ToolBox:
    def __init__(self, ctx: AgentContext | None = None):
        self.ctx = ctx or AgentContext()
        self.predictor = get_predictor()

    def _normalize_make(self, make: str) -> str:
        car, _ = self.predictor.normalize_car({"make": make, "model": "", "style": "Sedan", "fuel_type": "Petrol",
                                               "transmission": "Manual", "year": config.SNAPSHOT_YEAR,
                                               "distance_km": 0})
        return car["make"]

    # ---------- БД + ML ----------

    def search_listings(
        self,
        budget_max_eur: float | None = None,
        budget_min_eur: float | None = None,
        makes: list[str] | None = None,
        model: str | None = None,
        body_styles: list[BodyStyle] | None = None,
        fuel_types: list[Fuel] | None = None,
        transmission: Transmission | None = None,
        year_min: int | None = None,
        year_max: int | None = None,
        max_distance_km: float | None = None,
        sort_by: Literal["deal", "price", "year", "distance"] = "deal",
        include_suspicious: bool = False,
        limit: int = 8,
    ) -> dict[str, Any]:
        """Ищет объявления о продаже в базе 999.md (срез 2021 г., цены в евро) по критериям покупателя.
        Для каждого объявления возвращает цену продавца, справедливую цену ML-модели, выгоду deal_pct
        (доля, на которую цена ниже справедливой), deal_score (выгода в единицах типичного разброса цен
        сегмента: > 1 — заметно дешевле рынка) и вердикт. Поле risk означает проблему в объявлении
        (например, подозрительно малый пробег): такое объявление не рекомендуй как лучшее, а если других
        вариантов нет — только с действием VERIFY. Вызывай, когда пользователь хочет подобрать автомобиль,
        и когда нужно предложить альтернативы завышенному предложению.

        Args:
            budget_max_eur: Максимальная цена в евро.
            budget_min_eur: Минимальная цена в евро.
            makes: Марки, например ["Toyota", "Volkswagen"].
            model: Модель (только вместе с одной маркой), например "Passat".
            body_styles: Типы кузова.
            fuel_types: Типы топлива.
            transmission: Коробка передач.
            year_min: Минимальный год выпуска.
            year_max: Максимальный год выпуска.
            max_distance_km: Максимальный пробег, км.
            sort_by: deal — по убыванию deal_score; price — дешёвые; year — новые; distance — малый пробег.
            include_suspicious: Включать ли «подозрительно дешёвые» объявления (по умолчанию нет).
            limit: Сколько объявлений вернуть (1–20).
        """
        makes_norm = [self._normalize_make(m) for m in makes] if makes else None
        model_norm = None
        if model and makes_norm and len(makes_norm) == 1:
            car, _ = self.predictor.normalize_car({"make": makes_norm[0], "model": model, "style": "Sedan",
                                                   "fuel_type": "Petrol", "transmission": "Manual",
                                                   "year": config.SNAPSHOT_YEAR, "distance_km": 0})
            model_norm = car["model"]
        verdicts = None if include_suspicious else ["below_market", "fair", "above_market", "overpriced"]
        rows, total = db.search_listings(
            budget_min=budget_min_eur, budget_max=budget_max_eur, makes=makes_norm, model=model_norm,
            styles=list(body_styles) if body_styles else None, fuel_types=list(fuel_types) if fuel_types else None,
            transmission=transmission, year_min=year_min, year_max=year_max, max_distance_km=max_distance_km,
            verdicts=verdicts, order_by=sort_by, limit=max(1, min(int(limit), 20)),
        )
        listings = rows[LISTING_FIELDS].to_dict(orient="records")
        for item in listings:
            item["verdict_label"] = VERDICTS.get(item["verdict"], {}).get("label", item["verdict"])
            item["mileage"] = fmt.km(item["distance_km"])  # «5 888 км» — модель не путает разряды
            risk = suspicious_mileage(item["year"], item["distance_km"])
            if risk:
                item["risk"] = risk
        result = _clean({
            "filters": {"budget_max_eur": budget_max_eur, "budget_min_eur": budget_min_eur, "makes": makes_norm,
                        "model": model_norm, "body_styles": body_styles, "fuel_types": fuel_types,
                        "transmission": transmission, "year_min": year_min, "year_max": year_max,
                        "max_distance_km": max_distance_km},
            "total_found": total,
            "listings": listings,
            "note": "Справедливая цена — out-of-fold оценка модели (модель не видела это объявление при обучении).",
        })
        self.ctx.searches.append(result)
        return result

    def estimate_price(
        self,
        make: str,
        model: str,
        year: int,
        distance_km: float,
        engine_cc: float,
        fuel_type: Fuel,
        transmission: Transmission,
        body_style: BodyStyle,
        asking_price_eur: float | None = None,
        listing_year: int | None = None,
    ) -> dict[str, Any]:
        """Оценивает справедливую рыночную цену автомобиля ML-моделью (LightGBM) и объясняет её (SHAP).
        Возвращает оценку, интервалы 50% и 90%, а если указана цена продавца — вердикт и отклонение.
        Вызывай для любой оценки конкретного автомобиля; не называй цены без этого инструмента.

        Args:
            make: Марка, например "Volkswagen".
            model: Модель, например "Passat".
            year: Год выпуска.
            distance_km: Пробег, км.
            engine_cc: Объём двигателя, см³ (2.0 л = 2000; для электромобиля 0).
            fuel_type: Тип топлива.
            transmission: Коробка передач.
            body_style: Тип кузова.
            asking_price_eur: Цена продавца в евро, если известна.
            listing_year: Год объявления для расчёта возраста (по умолчанию 2021 — год среза данных).
        """
        car = {"make": make, "model": model, "year": year, "distance_km": distance_km, "engine_cc": engine_cc,
               "fuel_type": fuel_type, "transmission": transmission, "style": body_style,
               "listing_year": listing_year or config.SNAPSHOT_YEAR}
        valuation = self.predictor.valuate(car, asking_price=asking_price_eur, explain=True, top_k=6)
        db.log_prediction(valuation["car"], valuation["fair_price_eur"], valuation.get("verdict"),
                          asking_price_eur, source="agent", model_version=self.predictor.version)
        valuation = _clean(valuation)
        self.ctx.valuations.append(valuation)
        exp = valuation["explanation"]
        return {
            **{k: v for k, v in valuation.items() if k != "explanation"},
            "explanation": {
                "base_price_eur": exp["base_price_eur"],
                "note": "Вклады признаков относительно типичного автомобиля на рынке (базовая цена).",
                "factors": [{"feature": f["label"], "value": f["value"], "effect_pct": round(f["effect_pct"], 3),
                             "effect_eur": round(f["effect_eur"])} for f in exp["factors"]],
            },
            "model_quality": {"typical_error_pct": round(self.predictor.card["test_metrics"]["medape"], 3),
                              "mape": round(self.predictor.card["test_metrics"]["mape"], 3)},
        }

    def get_market_stats(self, make: str, model: str | None = None, year_min: int | None = None,
                         year_max: int | None = None) -> dict[str, Any]:
        """Статистика рынка по марке (и модели) из базы объявлений: число предложений (ликвидность),
        квартили цены, медианный пробег и возраст, цена по годам выпуска. Вызывай, чтобы дать контекст
        рынка к оценке или сравнить варианты.

        Args:
            make: Марка.
            model: Модель (необязательно).
            year_min: Минимальный год выпуска.
            year_max: Максимальный год выпуска.
        """
        make_norm = self._normalize_make(make)
        model_norm = None
        if model:
            car, _ = self.predictor.normalize_car({"make": make_norm, "model": model, "style": "Sedan",
                                                   "fuel_type": "Petrol", "transmission": "Manual",
                                                   "year": config.SNAPSHOT_YEAR, "distance_km": 0})
            model_norm = car["model"]
        df = db.market_slice(make_norm, model_norm, year_min, year_max)
        if df.empty:
            result = {"make": make_norm, "model": model_norm, "listings": 0, "liquidity": "нет предложений"}
        else:
            n = len(df)
            by_year = (df.groupby("year")["price_eur"].agg(["median", "size"]).tail(10).reset_index()
                       .rename(columns={"median": "median_price_eur", "size": "listings"}))
            result = {
                "make": make_norm, "model": model_norm, "year_range": [year_min, year_max],
                "listings": n,
                "liquidity": "высокая" if n >= 100 else "средняя" if n >= 20 else "низкая",
                "price_eur": {"p25": df["price_eur"].quantile(0.25), "median": df["price_eur"].median(),
                              "p75": df["price_eur"].quantile(0.75)},
                "median_distance_km": df["distance_km"].median(),
                "median_age_years": float((df["listing_year"] - df["year"]).median()),
                "automatic_share": float((df["transmission"] == "Automatic").mean()),
                "fuel_mix": df["fuel_type"].value_counts(normalize=True).head(3).round(3).to_dict(),
                "median_price_by_year": by_year.to_dict(orient="records"),
                "share_below_market": float(df["verdict"].isin(["below_market", "suspiciously_cheap"]).mean()),
            }
        result = _clean(result)
        self.ctx.market_stats.append(result)
        return result

    # ---------- внешние API ----------

    def check_recalls(self, make: str, model: str, year: int) -> dict[str, Any]:
        """Проверяет отзывные кампании и жалобы владельцев по базе NHTSA (открытый API правительства США).
        Вызывай для финальных кандидатов перед рекомендацией покупки. Данные относятся к рынку США:
        если модель там не продавалась, записей не будет.

        Args:
            make: Марка.
            model: Модель.
            year: Год выпуска.
        """
        make_norm = self._normalize_make(make)
        result = _clean(nhtsa.check_recalls(make_norm, model, int(year)))
        self.ctx.recalls.append(result)
        return result

    def convert_currency(self, amount_eur: float, to_currency: Literal["MDL", "USD", "RON", "UAH"] = "MDL") -> dict[str, Any]:
        """Переводит сумму из евро в леи (или USD/RON/UAH) по официальному курсу Национального банка Молдовы
        на сегодня. Вызывай, когда пользователь думает в леях или просит цену в другой валюте.

        Args:
            amount_eur: Сумма в евро.
            to_currency: Целевая валюта.
        """
        result = bnm.convert_from_eur(amount_eur, to_currency)
        self.ctx.currency.append(result)
        return result

    # ---------- отчёт, согласование, решение ----------

    def create_report(self, title: str, conclusion: str) -> dict[str, Any]:
        """Формирует HTML-отчёт по результатам анализа (оценка, SHAP-факторы, рынок, отзывы, найденные
        объявления, рекомендация). Вызывай, если пользователь просит отчёт или перед заявкой на согласование.

        Args:
            title: Заголовок отчёта.
            conclusion: Итоговый вывод агента (2–5 предложений).
        """
        from car_advisor.reports.report import build_report

        report = build_report(self.ctx, title=title, conclusion=conclusion)
        self.ctx.report = report
        return report

    def request_manager_approval(self, action: Action, summary: str, target_price_eur: float | None = None,
                                 listing_ids: list[int] | None = None,
                                 client_email: str | None = None) -> dict[str, Any]:
        """Отправляет рекомендацию на согласование менеджеру через n8n (human-in-the-loop). Менеджер
        одобряет или отклоняет заявку; только после одобрения n8n записывает сделку в Google Sheets и
        уведомляет клиента. Вызывай ТОЛЬКО если пользователь явно попросил отправить заявку менеджеру.

        Args:
            action: Рекомендуемое действие.
            summary: Краткое обоснование для менеджера.
            target_price_eur: Целевая цена сделки в евро (для NEGOTIATE/BUY).
            listing_ids: Номера рекомендованных объявлений из базы.
            client_email: Email клиента для уведомления после одобрения.
        """
        approval_id = str(uuid.uuid4())
        valuation = self.ctx.valuations[-1] if self.ctx.valuations else None
        known = self.ctx.known_emails
        if client_email and known is not None and client_email.strip().lower() not in known:
            client_email = None  # модель подставила адрес, которого пользователь не указывал
        if not client_email and known and len(known) == 1:
            client_email = next(iter(known))
        payload = _clean({
            "approval_id": approval_id,
            "run_id": self.ctx.run_id,
            "action": action,
            "action_label": ACTIONS[action],
            "summary": summary,
            "target_price_eur": target_price_eur,
            "listing_ids": listing_ids or [],
            "client_email": client_email,
            "car": valuation["car"] if valuation else None,
            "asking_price_eur": valuation.get("asking_price_eur") if valuation else None,
            "fair_price_eur": valuation["fair_price_eur"] if valuation else None,
            "verdict": valuation.get("verdict_label") if valuation else None,
            "report_url": self.ctx.report["url"] if self.ctx.report else None,
            "register_url": f"{config.API_BASE_URL}/approvals/{approval_id}/resume-url",
            "callback_url": f"{config.API_BASE_URL}/approvals/{approval_id}/decision",
        })
        channel = "n8n" if n8n.n8n_enabled() else "local"
        db.create_approval(action, summary, payload, channel=channel, agent_run_id=self.ctx.run_id,
                           approval_id=approval_id)
        delivery = n8n.send_to_n8n(payload) if channel == "n8n" else {"sent": False}
        if channel == "n8n" and not delivery["sent"]:
            db.update_approval(approval_id, channel="local", comment=delivery["reason"])
            channel = "local"
        result = {
            "approval_id": approval_id, "status": "pending", "channel": channel,
            "message": ("Заявка отправлена в n8n: менеджер получит уведомление и примет решение."
                        if channel == "n8n" else
                        "Заявка создана и ждёт решения менеджера на странице «Согласования» веб-приложения."),
            "n8n": delivery,
        }
        self.ctx.approval = result
        return result

    def submit_recommendation(self, action: Action, confidence: Literal["high", "medium", "low"], summary: str,
                              reasons: list[str], risks: list[str], next_steps: list[str],
                              target_price_eur: float | None = None,
                              listing_ids: list[int] | None = None) -> dict[str, Any]:
        """Фиксирует итоговое решение агента. Вызови ровно один раз в конце анализа, до финального ответа.

        Args:
            action: BUY — покупать; NEGOTIATE — торговаться до целевой цены; VERIFY — подозрительно дёшево,
                проверить перед сделкой; AVOID — отказаться; CONSIDER_ALTERNATIVES — выгодных вариантов нет.
            confidence: Уверенность в рекомендации.
            summary: Итог в 1–2 предложениях.
            reasons: 2–4 главные причины (с цифрами из инструментов).
            risks: Риски и ограничения.
            next_steps: Конкретные следующие шаги для покупателя.
            target_price_eur: Целевая цена сделки в евро, если уместно.
            listing_ids: Номера рекомендованных объявлений из базы (для подбора).
        """
        problem = self._check_recommendation(action, target_price_eur)
        if problem:  # решение противоречит правилам — модель получает объяснение и вызывает инструмент заново
            return {"saved": False, "error": problem}
        asking = next((v["asking_price_eur"] for v in reversed(self.ctx.valuations)
                       if v.get("asking_price_eur") is not None), None)
        if action == "BUY" and asking is not None and target_price_eur is not None and target_price_eur > asking:
            target_price_eur = asking  # покупать дороже, чем просит продавец, бессмысленно (как в офлайн-агенте)
        self.ctx.recommendation = _clean({
            "action": action, "action_label": ACTIONS[action], "confidence": confidence, "summary": summary,
            "reasons": reasons, "risks": risks, "next_steps": next_steps,
            "target_price_eur": target_price_eur, "listing_ids": listing_ids or [],
        })
        return {"saved": True, "action": action}

    def _check_recommendation(self, action: str, target_price_eur: float | None) -> str | None:
        """Проверка решения по последней оценке с ценой продавца: торг возможен только вниз и только
        когда цена не ниже рынка (LLM иногда выбирает NEGOTIATE с целевой ценой выше цены продавца)."""
        valuation = next((v for v in reversed(self.ctx.valuations) if v.get("asking_price_eur") is not None), None)
        if action != "NEGOTIATE" or valuation is None:
            return None
        asking = float(valuation["asking_price_eur"])
        if valuation.get("verdict") in ("below_market", "suspiciously_cheap"):
            return (f"Вердикт модели — «{valuation.get('verdict_label')}»: цена продавца {fmt.eur(asking)} ниже рынка "
                    f"(оценка {fmt.eur(valuation['fair_price_eur'])}). По правилам это BUY или VERIFY, а риски "
                    "(пробег, состояние) укажи в risks. Вызови submit_recommendation заново.")
        if target_price_eur is not None and float(target_price_eur) >= asking:
            return (f"Целевая цена торга {fmt.eur(target_price_eur)} не ниже цены продавца {fmt.eur(asking)}: "
                    "торговаться имеет смысл только вниз (ориентир — справедливая оценка). Вызови "
                    "submit_recommendation заново.")
        return None

    TOOL_NAMES = ["search_listings", "estimate_price", "get_market_stats", "check_recalls", "convert_currency",
                  "create_report", "request_manager_approval", "submit_recommendation"]

    def call(self, name: str, **kwargs: Any) -> dict[str, Any]:
        if name not in self.TOOL_NAMES:
            raise ValueError(f"Неизвестный инструмент {name}")
        return getattr(self, name)(**kwargs)


def claude_tools(toolbox: ToolBox) -> list:
    """Инструменты для Claude tool runner: схема строится из сигнатуры и docstring, результат — JSON-строка."""
    from anthropic import beta_tool

    def as_json_tool(method):
        @functools.wraps(method)
        def wrapper(**kwargs):
            return json.dumps(method(**kwargs), ensure_ascii=False, default=str)
        return beta_tool(wrapper)

    return [as_json_tool(getattr(toolbox, name)) for name in ToolBox.TOOL_NAMES]
