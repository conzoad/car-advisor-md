"""HTML-отчёт по результатам работы AI-агента (инструмент create_report).
Отчёт самодостаточный (inline CSS/SVG), открывается в браузере и доступен через API: GET /reports/{id}."""

from __future__ import annotations

import html
import uuid
from datetime import datetime
from typing import TYPE_CHECKING, Any

from car_advisor import config, fmt, viz

if TYPE_CHECKING:
    from car_advisor.agent.tools import AgentContext

CONFIDENCE = {"high": "высокая", "medium": "средняя", "low": "низкая"}

CSS = """
:root { --bg:#f9f9f7; --surface:#fcfcfb; --ink:#0b0b0b; --ink2:#52514e; --muted:#898781; --line:#e1e0d9;
        --pos:#e34948; --neg:#2a78d6; --good:#0ca30c; --warn:#fab219; --serious:#ec835a; --crit:#d03b3b; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#0d0d0d; --surface:#1a1a19; --ink:#ffffff; --ink2:#c3c2b7; --line:#2c2c2a; --pos:#e66767; --neg:#3987e5; }
}
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--ink); font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif; }
main { max-width: 880px; margin: 0 auto; padding: 32px 16px 48px; }
h1 { font-size: 26px; margin: 0 0 4px; } h2 { font-size: 18px; margin: 28px 0 10px; }
.meta { color: var(--muted); font-size: 13px; }
.card { background: var(--surface); border: 1px solid var(--line); border-radius: 12px; padding: 16px 20px; margin: 12px 0; }
.badge { display:inline-block; padding: 3px 10px; border-radius: 999px; font-weight: 600; font-size: 14px;
         border: 1px solid var(--line); }
.kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 12px; }
.kpi .label { color: var(--ink2); font-size: 13px; } .kpi .value { font-size: 22px; font-weight: 600; }
table { width: 100%; border-collapse: collapse; font-size: 14px; }
th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--line); vertical-align: top; }
th { color: var(--ink2); font-weight: 600; } td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
ul { margin: 6px 0; padding-left: 20px; }
.bar-pos { fill: var(--pos); } .bar-neg { fill: var(--neg); } .axis { stroke: var(--muted); stroke-width: 1; }
svg text { fill: var(--ink2); font-size: 12px; }
footer { margin-top: 32px; color: var(--muted); font-size: 12px; }
"""


def _e(value: Any) -> str:
    return html.escape("" if value is None else str(value))


def _eur(value: Any) -> str:
    return fmt.eur(value)


def _pct(value: Any) -> str:
    return "—" if value is None else f"{float(value):+.0%}"


def _shap_svg(factors: list[dict[str, Any]]) -> str:
    """Горизонтальные столбики вклада признаков: красный — повышает цену, синий — снижает."""
    width, row, label_w, value_w = 680, 26, 200, 140
    plot_w = width - label_w - value_w
    max_abs = max(abs(f["effect_eur"]) for f in factors) or 1
    mid = label_w + plot_w / 2
    parts = [f'<svg viewBox="0 0 {width} {row * len(factors) + 8}" width="100%" role="img" '
             f'aria-label="Вклад признаков в оценку цены">',
             f'<line class="axis" x1="{mid}" y1="0" x2="{mid}" y2="{row * len(factors)}"/>']
    for i, f in enumerate(factors):
        y = i * row + 4
        w = abs(f["effect_eur"]) / max_abs * (plot_w / 2 - 4)
        x = mid if f["effect_eur"] >= 0 else mid - w
        cls = "bar-pos" if f["effect_eur"] >= 0 else "bar-neg"
        label = f["label"] + (f" ({f['value']})" if f.get("value") else "")
        parts.append(f'<text x="{label_w - 8}" y="{y + 15}" text-anchor="end">{_e(label)}</text>')
        parts.append(f'<rect class="{cls}" x="{x:.1f}" y="{y + 3}" width="{max(w, 1):.1f}" height="16" rx="3"/>')
        parts.append(f'<text x="{width - 4}" y="{y + 15}" text-anchor="end">'
                     f'{"+" if f["effect_eur"] >= 0 else "−"}{_e(_eur(abs(f["effect_eur"])))} ({f["effect_pct"]:+.0%})</text>')
    parts.append("</svg>")
    return "".join(parts)


def _valuation_html(v: dict[str, Any]) -> str:
    car = v["car"]
    engine = "электро" if car["engine_cc"] == 0 else f"{car['engine_cc'] / 1000:.1f} л"
    rows = [
        ("Автомобиль", f"{car['make']} {car['model']}, {car['year']}"),
        ("Кузов / КПП / топливо", f"{car['style']} / {car['transmission']} / {car['fuel_type']}"),
        ("Пробег / двигатель", f"{fmt.km(car['distance_km'])} / {engine}"),
    ]
    kpis = [("Справедливая цена", _eur(v["fair_price_eur"])),
            ("Интервал 50%", f"{_eur(v['range50_eur'][0])} – {_eur(v['range50_eur'][1])}"),
            ("Интервал 90%", f"{_eur(v['range90_eur'][0])} – {_eur(v['range90_eur'][1])}")]
    verdict = ""
    if v.get("asking_price_eur") is not None:
        kpis.insert(0, ("Цена продавца", _eur(v["asking_price_eur"])))
        verdict = (f'<p><span class="badge">{_e(v["verdict_label"])}</span> '
                   f'<span class="meta">цена продавца {_pct(-v["deal_pct"])} к справедливой оценке</span></p>')
    out = [verdict, '<div class="card"><table>']
    out += [f"<tr><th>{_e(k)}</th><td>{_e(val)}</td></tr>" for k, val in rows]
    out.append('</table></div><div class="kpis">')
    out += [f'<div class="card kpi"><div class="label">{_e(k)}</div><div class="value">{_e(val)}</div></div>'
            for k, val in kpis]
    out.append("</div>")
    exp = v.get("explanation")
    if exp:
        out.append(f'<div class="card"><p class="meta">Базовая цена типичного автомобиля на рынке — '
                   f'{_eur(exp["base_price_eur"])}. Каждый признак сдвигает оценку (SHAP):</p>'
                   f'{_shap_svg(exp["factors"])}</div>')
    if v.get("warnings"):
        out.append('<div class="card"><b>Предупреждения модели</b><ul>'
                   + "".join(f"<li>{_e(w)}</li>" for w in v["warnings"]) + "</ul></div>")
    return "".join(out)


def build_report(ctx: AgentContext, title: str, conclusion: str) -> dict[str, Any]:
    from car_advisor.agent.tools import ACTIONS

    report_id = uuid.uuid4().hex[:12]
    parts = [f"<h1>{_e(title)}</h1>",
             f'<div class="meta">Car Advisor MD · {datetime.now():%d.%m.%Y %H:%M} · запуск агента {ctx.run_id[:8]}</div>']
    rec = ctx.recommendation
    if rec:
        color = {"BUY": viz.STATUS["good"], "NEGOTIATE": viz.STATUS["warning"], "VERIFY": viz.STATUS["critical"],
                 "AVOID": viz.STATUS["serious"], "CONSIDER_ALTERNATIVES": viz.STATUS["neutral"]}[rec["action"]]
        parts.append(f'<h2>Рекомендация</h2><div class="card"><span class="badge" style="border-color:{color}">'
                     f'● {_e(ACTIONS[rec["action"]])}</span> <span class="meta">уверенность: '
                     f'{_e(CONFIDENCE.get(rec["confidence"], rec["confidence"]))}'
                     f'{" · целевая цена " + _eur(rec["target_price_eur"]) if rec.get("target_price_eur") else ""}'
                     f'</span><p>{_e(rec["summary"])}</p>')
        for name, key in [("Причины", "reasons"), ("Риски", "risks"), ("Следующие шаги", "next_steps")]:
            if rec.get(key):
                parts.append(f"<b>{name}</b><ul>" + "".join(f"<li>{_e(x)}</li>" for x in rec[key]) + "</ul>")
        parts.append("</div>")
    parts.append(f'<h2>Вывод агента</h2><div class="card"><p>{_e(conclusion)}</p></div>')

    for v in ctx.valuations:
        parts.append("<h2>Оценка ML-модели</h2>" + _valuation_html(v))

    for m in ctx.market_stats:
        if not m.get("listings"):
            continue
        name = f"{m['make']} {m.get('model') or ''}".strip()
        years = [y for y in (m.get("year_range") or []) if y]
        if len(years) == 2:
            name += f", {years[0]}–{years[1]} гг."
        parts.append(f'<h2>Рынок: {_e(name)}</h2><div class="kpis">'
                     f'<div class="card kpi"><div class="label">Объявлений</div><div class="value">{m["listings"]}</div></div>'
                     f'<div class="card kpi"><div class="label">Ликвидность</div><div class="value">{_e(m["liquidity"])}</div></div>'
                     f'<div class="card kpi"><div class="label">Медианная цена</div><div class="value">{_eur(m["price_eur"]["median"])}</div></div>'
                     f'<div class="card kpi"><div class="label">Медианный пробег</div><div class="value">'
                     f'{fmt.km(m["median_distance_km"])}</div></div></div>')

    for r in ctx.recalls:
        name = f"{r.get('make')} {r.get('model')} {r.get('year')}"
        if not r.get("available"):
            body = f"<p>Данные недоступны: {_e(r.get('error'))}</p>"
        elif not r.get("found"):
            body = f"<p>{_e(r.get('note'))}</p>"
        else:
            body = (f"<p>Отзывных кампаний: <b>{r['recalls_count']}</b>, жалоб владельцев: <b>{r['complaints_count']}</b>"
                    f" (модели NHTSA: {_e(', '.join(r['nhtsa_models']))}).</p>")
            if r.get("top_complaint_components"):
                body += f"<p class='meta'>Чаще всего жалуются на: {_e(', '.join(r['top_complaint_components']))}</p>"
            if r.get("recalls"):
                body += "<table><tr><th>Кампания</th><th>Узел</th><th>Суть</th></tr>" + "".join(
                    f"<tr><td>{_e(x['campaign'])}</td><td>{_e(x['component'])}</td><td>{_e(x['summary'][:180])}…</td></tr>"
                    for x in r["recalls"]) + "</table>"
        parts.append(f'<h2>Отзывы и жалобы (NHTSA): {_e(name)}</h2><div class="card">{body}</div>')

    for s in ctx.searches:
        if not s["listings"]:
            continue
        parts.append(f'<h2>Подходящие объявления (найдено {s["total_found"]})</h2><div class="card"><table>'
                     '<tr><th>№</th><th>Автомобиль</th><th class="num">Пробег</th><th class="num">Цена</th>'
                     '<th class="num">Оценка</th><th>Вердикт</th></tr>' + "".join(
                         f'<tr><td>{x["id"]}</td><td>{_e(x["make"])} {_e(x["model"])}, {x["year"]}, '
                         f'{_e(x["fuel_type"])}, {_e(x["transmission"])}</td>'
                         f'<td class="num">{fmt.km(x["distance_km"])}</td><td class="num">{_eur(x["price_eur"])}</td>'
                         f'<td class="num">{_eur(x["fair_price_eur"])}</td><td>{_e(x["verdict_label"])}</td></tr>'
                         for x in s["listings"][:10]) + "</table></div>")

    for c in ctx.currency:
        if c.get("available"):
            parts.append(f'<p class="meta">Курс НБМ на {c["date"]}: 1 EUR = {c["rate"]} {c["currency"]}; '
                         f'{_eur(c["amount_eur"])} = {fmt.num(c["amount"])} {c["currency"]}.</p>')

    parts.append('<footer>Данные: объявления 999.md (Kaggle «Cars for sale in Moldova», CC0, 2021); NHTSA (США); '
                 'Национальный банк Молдовы. Оценка ML-модели — ориентир, а не гарантия цены сделки.</footer>')
    page = (f'<!doctype html><html lang="ru"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<title>{_e(title)}</title><style>{CSS}</style></head><body><main>{"".join(parts)}</main></body></html>')
    config.GENERATED_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path = config.GENERATED_REPORTS_DIR / f"{report_id}.html"
    path.write_text(page, encoding="utf-8")
    return {"report_id": report_id, "path": str(path), "url": f"{config.PUBLIC_API_URL}/reports/{report_id}"}
