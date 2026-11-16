"""Офлайн-агент: детерминированный планировщик для работы без ключа Claude API.
Использует те же инструменты и ту же логику принятия решения, что описана в системном промпте
LLM-агента, поэтому трассировка и результат имеют одинаковый формат."""

from __future__ import annotations

from typing import Any

from car_advisor import config, fmt
from car_advisor.agent.parsing import parse_preferences
from car_advisor.agent.tools import ACTIONS, ToolBox, suspicious_mileage

VERDICT_TO_ACTION = {
    "suspiciously_cheap": "VERIFY",
    "below_market": "BUY",
    "fair": "BUY",
    "above_market": "NEGOTIATE",
    "overpriced": "AVOID",
}
NEXT_STEPS = {
    "VERIFY": ["Не вносить предоплату до осмотра", "Проверить VIN, документы и историю обслуживания",
               "Пройти диагностику на СТО"],
    "BUY": ["Договориться об осмотре и диагностике на СТО", "Сверить VIN и документы",
            "При отсутствии скрытых дефектов — оформлять сделку"],
    "NEGOTIATE": ["Предложить продавцу цену, близкую к справедливой оценке",
                  "Аргументы для торга — факторы, снижающие цену", "Параллельно рассмотреть альтернативы"],
    "AVOID": ["Не покупать по текущей цене", "Рассмотреть альтернативы из базы объявлений"],
    "CONSIDER_ALTERNATIVES": ["Расширить бюджет или ослабить критерии", "Повторить поиск позже"],
}


class _Planner:
    def __init__(self, toolbox: ToolBox):
        self.tb = toolbox
        self.trace: list[dict[str, Any]] = []

    def think(self, text: str) -> None:
        self.trace.append({"type": "text", "text": text})

    def call(self, tool: str, **kwargs: Any) -> dict[str, Any]:
        kwargs = {k: v for k, v in kwargs.items() if v is not None}
        self.trace.append({"type": "tool_call", "tool": tool, "input": kwargs})
        try:
            result, is_error = self.tb.call(tool, **kwargs), False
        except Exception as exc:  # ошибка инструмента не должна обрывать рассуждение агента
            result, is_error = {"error": str(exc)}, True
        self.trace.append({"type": "tool_result", "tool": tool, "content": result, "is_error": is_error})
        return result

    # ---------- оценка конкретного автомобиля ----------

    def evaluate(self, car: dict[str, Any], asking: float | None) -> dict[str, Any]:
        self.think("План: оценить автомобиль ML-моделью → сравнить с рынком похожих лет → проверить отзывные "
                   "кампании → решение.")
        v = self.call("estimate_price", make=car["make"], model=car["model"], year=int(car["year"]),
                      distance_km=float(car["distance_km"]), engine_cc=float(car["engine_cc"]),
                      fuel_type=car["fuel_type"], transmission=car["transmission"], body_style=car["style"],
                      asking_price_eur=asking, listing_year=car.get("listing_year"))
        if "error" in v:
            return self.finish("CONSIDER_ALTERNATIVES", "low", f"Не удалось оценить автомобиль: {v['error']}",
                               [], [], NEXT_STEPS["CONSIDER_ALTERNATIVES"])
        norm = v["car"]
        market = self.call("get_market_stats", make=norm["make"], model=norm["model"],
                           year_min=norm["year"] - 2, year_max=norm["year"] + 2)
        recalls = self.call("check_recalls", make=norm["make"], model=norm["model"], year=norm["year"])

        fair, verdict = v["fair_price_eur"], v.get("verdict")
        factors = v["explanation"]["factors"]
        top = "; ".join(f"{f['feature']} ({f['value']}) {f['effect_pct']:+.0%}" for f in factors[:3] if f["value"])
        reasons = [f"Справедливая цена по модели — {fmt.eur(fair)} (типичный диапазон "
                   f"{fmt.eur(v['range50_eur'][0])} – {fmt.eur(v['range50_eur'][1])})",
                   f"Главные факторы цены: {top}"]
        if asking is not None:
            reasons.insert(1, f"Цена продавца {fmt.eur(asking)} — {-v['deal_pct']:+.0%} к оценке "
                              f"({v['verdict_label'].lower()})")
        if market.get("listings"):
            reasons.append(f"Похожих объявлений {norm['make']} {norm['model']} {norm['year'] - 2}–{norm['year'] + 2} "
                           f"гг.: {market['listings']}, медианная цена {fmt.eur(market['price_eur']['median'])}")

        risks = list(v.get("warnings", []))
        age = norm["listing_year"] - norm["year"]
        km_per_year = norm["distance_km"] / (age + 1)
        if km_per_year > 30_000:
            risks.append(f"Интенсивная эксплуатация: ≈{fmt.km(km_per_year)} в год")
        low_mileage = suspicious_mileage(norm["year"], norm["distance_km"], norm["listing_year"])
        if low_mileage:
            risks.append(low_mileage)
        if market.get("listings", 0) < 20:
            risks.append("Мало похожих объявлений — низкая ликвидность и менее точная оценка")
        if recalls.get("found") and recalls.get("recalls_count"):
            risks.append(f"Отзывных кампаний NHTSA: {recalls['recalls_count']} — проверить, выполнены ли работы")
        if recalls.get("found") and recalls.get("top_complaint_components"):
            risks.append("Частые жалобы владельцев (США): " + ", ".join(recalls["top_complaint_components"]).lower())

        action = VERDICT_TO_ACTION[verdict] if verdict else "NEGOTIATE"
        target = {"VERIFY": None, "BUY": min(asking or fair, fair)}.get(action, fair)
        alternatives: list[int] = []
        if action == "AVOID":
            self.think("Цена сильно завышена — ищу альтернативы той же модели в пределах бюджета.")
            alt = self.call("search_listings", makes=[norm["make"]], model=norm["model"], budget_max_eur=asking,
                            year_min=norm["year"] - 2, sort_by="deal", limit=3)
            if not alt.get("listings"):
                alt = self.call("search_listings", body_styles=[norm["style"]], budget_max_eur=asking,
                                year_min=norm["year"] - 2, sort_by="deal", limit=3)
            alternatives = [x["id"] for x in alt.get("listings", [])]
            if alternatives:
                reasons.append(f"Есть альтернативы дешевле рынка: объявления № {', '.join(map(str, alternatives))}")

        self.call("convert_currency", amount_eur=float(target or fair), to_currency="MDL")
        confidence = "low" if v.get("warnings") else "high" if market.get("listings", 0) >= 50 else "medium"
        if action == "VERIFY":
            summary = (f"Цена {fmt.eur(asking)} подозрительно низкая для такого автомобиля (оценка {fmt.eur(fair)}) — "
                       "возможны скрытые дефекты, проблемы с документами или мошенничество.")
        elif action == "BUY":
            summary = f"Предложение выгодное или рыночное: {fmt.eur(asking)} при справедливой цене {fmt.eur(fair)}."
        elif action == "NEGOTIATE" and asking is not None:
            summary = f"Цена {fmt.eur(asking)} выше рынка — торговаться до ≈{fmt.eur(fair)}."
        elif action == "NEGOTIATE":
            summary = f"Справедливая цена ≈{fmt.eur(fair)}; не переплачивать выше {fmt.eur(v['range50_eur'][1])}."
        else:
            summary = f"Цена {fmt.eur(asking)} сильно завышена (оценка {fmt.eur(fair)}) — лучше рассмотреть альтернативы."
        return self.finish(action, confidence, summary, reasons, risks, NEXT_STEPS[action],
                           target_price=round(target) if target else None, listing_ids=alternatives)

    # ---------- подбор автомобиля ----------

    def select(self, prefs: dict[str, Any]) -> dict[str, Any]:
        prefs = dict(prefs)
        if "budget_max_mdl" in prefs:
            rate = self.call("convert_currency", amount_eur=1.0, to_currency="MDL")
            budget_mdl = prefs.pop("budget_max_mdl")
            if rate.get("available"):
                prefs["budget_max_eur"] = round(budget_mdl / rate["rate"])
                self.think(f"Бюджет {fmt.num(budget_mdl)} MDL ≈ {fmt.eur(prefs['budget_max_eur'])} по курсу НБМ.")
        if prefs.get("budget_max_eur") and not prefs.get("budget_min_eur"):
            prefs["budget_min_eur"] = round(prefs["budget_max_eur"] * 0.5)
            self.think(f"Ищу в диапазоне {fmt.eur(prefs['budget_min_eur'])} – {fmt.eur(prefs['budget_max_eur'])}, "
                       "чтобы не предлагать слишком старые и дешёвые варианты.")
        self.think(f"План: найти объявления по критериям → выбрать самые выгодные относительно оценки модели "
                   f"→ проверить отзывы → рекомендовать. Критерии: {prefs}")
        search = self.call("search_listings", **prefs, sort_by="deal", limit=8)
        if not search.get("listings"):
            relaxed = dict(prefs)
            if relaxed.get("budget_max_eur"):
                relaxed["budget_max_eur"] = round(relaxed["budget_max_eur"] * 1.15)
                relaxed.pop("budget_min_eur", None)
            if relaxed.get("year_min"):
                relaxed["year_min"] -= 2
            relaxed.pop("max_distance_km", None)
            self.think("По точным критериям ничего нет — ослабляю: бюджет +15%, год −2, без ограничения пробега.")
            search = self.call("search_listings", **relaxed, sort_by="deal", limit=8)
        listings = search.get("listings", [])
        if not listings:
            return self.finish("CONSIDER_ALTERNATIVES", "medium", "Подходящих объявлений не найдено.",
                               ["Поиск по базе не дал результатов даже с ослабленными критериями"], [],
                               NEXT_STEPS["CONSIDER_ALTERNATIVES"])

        good = [x for x in listings if x["verdict"] in ("below_market", "fair")] or listings
        # объявления с подозрительно малым пробегом выглядят «выгодными» из-за ошибки в данных — в конец списка
        doubtful = [x["id"] for x in good if suspicious_mileage(x["year"], x["distance_km"])]
        if doubtful:
            self.think(f"Объявления № {', '.join(map(str, doubtful))}: пробег подозрительно мал для возраста — "
                       "рассматриваю их только если других вариантов нет.")
        candidates = ([x for x in good if x["id"] not in doubtful] or good)[:3]
        recalls = {x["id"]: self.call("check_recalls", make=x["make"], model=x["model"], year=x["year"])
                   for x in candidates}
        # выгода важнее всего, но каждая отзывная кампания немного снижает приоритет варианта
        best = max(candidates, key=lambda x: (x["deal_score"] or 0) - 0.2 * (recalls[x["id"]].get("recalls_count") or 0))
        market = self.call("get_market_stats", make=best["make"], model=best["model"])
        self.call("convert_currency", amount_eur=float(best["price_eur"]), to_currency="MDL")

        best_low_mileage = suspicious_mileage(best["year"], best["distance_km"])
        action = ("VERIFY" if best_low_mileage else
                  "BUY" if best["verdict"] in ("below_market", "fair") else "NEGOTIATE")
        reasons = [
            f"Лучший вариант: № {best['id']} — {best['make']} {best['model']} {best['year']}, {fmt.km(best['distance_km'])}, "
            f"{fmt.eur(best['price_eur'])} при справедливой цене {fmt.eur(best['fair_price_eur'])} "
            f"(дешевле оценки на {best['deal_pct']:.0%})",
            f"Объявлений по критериям: {search['total_found']}; отобраны самые выгодные относительно оценки модели",
        ]
        if market.get("listings"):
            reasons.append(f"Ликвидность модели: {market['liquidity']} (объявлений в базе: {market['listings']})")
        skipped = [i for i in doubtful if i not in {x["id"] for x in candidates}]
        if skipped:
            reasons.append(f"Не рекомендую объявления № {', '.join(map(str, skipped))}: пробег подозрительно мал "
                           "для возраста (вероятна ошибка в объявлении)")
        risks = [best_low_mileage] if best_low_mileage else []
        r = recalls[best["id"]]
        if r.get("found") and r.get("recalls_count"):
            risks.append(f"Отзывных кампаний NHTSA для {best['make']} {best['model']} {best['year']}: {r['recalls_count']}")
        if best["distance_km"] / (config.SNAPSHOT_YEAR - best["year"] + 1) > 30_000:
            risks.append("Высокий пробег в год — внимательная диагностика двигателя и КПП")
        risks.append("Цены — срез рынка 2021 года; актуальность объявления нужно проверить на 999.md")
        others = [x["id"] for x in candidates if x["id"] != best["id"]]
        summary = (f"Рекомендую объявление № {best['id']}: {best['make']} {best['model']} {best['year']} за "
                   f"{fmt.eur(best['price_eur'])}" + (f"; запасные варианты — № {', '.join(map(str, others))}." if others else "."))
        if best_low_mileage:
            summary = (f"Самый выгодный по цене вариант — № {best['id']} ({best['make']} {best['model']} {best['year']}, "
                       f"{fmt.eur(best['price_eur'])}), но пробег {fmt.km(best['distance_km'])} подозрительно мал: "
                       "покупать только после проверки истории и VIN.")
        return self.finish(action, "medium", summary, reasons, risks, NEXT_STEPS[action],
                           target_price=round(min(best["price_eur"], best["fair_price_eur"])),
                           listing_ids=[best["id"], *others])

    def finish(self, action: str, confidence: str, summary: str, reasons: list[str], risks: list[str],
               next_steps: list[str], target_price: float | None = None,
               listing_ids: list[int] | None = None) -> dict[str, Any]:
        self.call("submit_recommendation", action=action, confidence=confidence, summary=summary, reasons=reasons,
                  risks=risks, next_steps=next_steps, target_price_eur=target_price, listing_ids=listing_ids)
        return self.tb.ctx.recommendation or {}


def compose_answer(rec: dict[str, Any], approval: dict[str, Any] | None, report: dict[str, Any] | None) -> str:
    lines = [f"**{ACTIONS[rec['action']]}.** {rec['summary']}", ""]
    lines += [f"- {r}" for r in rec.get("reasons", [])]
    if rec.get("risks"):
        lines += ["", "Риски: " + "; ".join(rec["risks"]) + "."]
    if rec.get("next_steps"):
        lines += ["", "Следующий шаг: " + rec["next_steps"][0] + "."]
    if report:
        lines += ["", f"Отчёт: {report['url']}"]
    if approval:
        lines += ["", approval["message"]]
    return "\n".join(lines)


def run_offline_agent(task: str | None, text: str, car: dict[str, Any] | None, asking: float | None,
                      preferences: dict[str, Any] | None, request_approval: bool, client_email: str | None,
                      toolbox: ToolBox) -> dict[str, Any]:
    planner = _Planner(toolbox)
    if task is None:
        task = "evaluate" if car else "select"
    if task == "evaluate":
        if not car:
            raise ValueError("Для оценки в офлайн-режиме заполните параметры автомобиля в форме")
        rec = planner.evaluate(car, asking)
    else:
        prefs = preferences or parse_preferences(text)
        if not prefs:
            raise ValueError("Не удалось распознать критерии подбора. Укажите, например: "
                             "«универсал до 8000 евро, дизель, автомат, не старше 2012»")
        rec = planner.select(prefs)

    if request_approval and rec:
        planner.call("create_report", title=f"Рекомендация: {ACTIONS[rec['action']]}", conclusion=rec["summary"])
        planner.call("request_manager_approval", action=rec["action"], summary=rec["summary"],
                     target_price_eur=rec.get("target_price_eur"), listing_ids=rec.get("listing_ids"),
                     client_email=client_email)
    final_text = compose_answer(rec, toolbox.ctx.approval, toolbox.ctx.report) if rec else ""
    planner.think(final_text)
    return {"final_text": final_text, "trace": planner.trace, "usage": None, "model": "offline-planner",
            "stop_reason": "end_turn"}
