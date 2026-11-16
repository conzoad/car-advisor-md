"""REST API (FastAPI): оценка цены, подбор, AI-агент, согласования для n8n, отчёты и мониторинг.

Запуск: uvicorn car_advisor.api.main:app --reload --port 8000   (документация: http://localhost:8000/docs)
"""

from __future__ import annotations

import re
from typing import Any, Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
from sqlalchemy.exc import SQLAlchemyError

from car_advisor import __version__, config
from car_advisor.agent.service import AgentRequest, run_agent
from car_advisor.agent.tools import ToolBox
from car_advisor.data import database as db
from car_advisor.ml.predict import get_predictor
from car_advisor.monitoring.drift import drift_report, load_current, load_reference

app = FastAPI(
    title="Car Advisor MD API",
    version=__version__,
    description="Подбор автомобилей и оценка рыночной цены на открытых данных рынка Молдовы (999.md): "
                "ML-модель + объяснения SHAP + AI-агент + согласования через n8n.",
)


@app.exception_handler(SQLAlchemyError)
@app.exception_handler(db.DatabaseUnavailable)
async def database_unavailable(_request: Request, exc: Exception) -> JSONResponse:
    """Недоступная БД — понятный ответ 503 вместо «Internal Server Error»."""
    return JSONResponse(status_code=503, content={
        "detail": f"База данных недоступна: {db.describe_db_error(exc)}. "
                  "Проверьте DATABASE_URL в .env или выполните make pipeline."})


class CarInput(BaseModel):
    make: str = Field(examples=["Volkswagen"])
    model: str = Field(examples=["Passat"])
    year: int = Field(ge=1950, le=2030, examples=[2014])
    style: str = Field(examples=["Universal"], description="Тип кузова")
    distance_km: float = Field(ge=0, le=2_000_000, examples=[210000])
    engine_cc: float = Field(ge=0, le=10_000, examples=[2000], description="Объём двигателя, см³ (0 — электро)")
    fuel_type: str = Field(examples=["Diesel"])
    transmission: str = Field(examples=["Automatic"])
    listing_year: int | None = Field(None, ge=1980, le=2035, description="Год объявления (по умолчанию 2021)")


class ValuationRequest(CarInput):
    asking_price_eur: float | None = Field(None, gt=0, examples=[11500])
    explain: bool = True


class BatchRequest(BaseModel):
    cars: list[ValuationRequest] = Field(max_length=1000)


class AgentRunRequest(BaseModel):
    text: str = Field("", examples=["Подбери семейный универсал до 8000 евро, дизель, автомат"])
    task: Literal["evaluate", "select"] | None = None
    car: CarInput | None = None
    asking_price_eur: float | None = Field(None, gt=0)
    preferences: dict[str, Any] | None = None
    request_approval: bool = False
    client_email: str | None = Field(None, pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
    mode: Literal["auto", "llm", "offline"] = "auto"


class ResumeUrl(BaseModel):
    resume_url: str = Field(description="URL продолжения ожидающего workflow n8n ($execution.resumeUrl)")


class Decision(BaseModel):
    decision: Literal["approved", "rejected"]
    decided_by: str | None = None
    comment: str | None = None


def _valuate(req: ValuationRequest, source: str) -> dict[str, Any]:
    predictor = get_predictor()
    car = req.model_dump(exclude={"asking_price_eur", "explain"})
    try:
        result = predictor.valuate(car, asking_price=req.asking_price_eur, explain=req.explain)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    try:  # оценке БД не нужна: если журнал недоступен, ответ всё равно возвращается
        db.log_prediction(result["car"], result["fair_price_eur"], result.get("verdict"), req.asking_price_eur,
                          source=source, model_version=predictor.version)
    except (SQLAlchemyError, db.DatabaseUnavailable) as exc:
        result["warnings"].append(f"Оценка не записана в журнал: {db.describe_db_error(exc)}")
    return result


@app.get("/health", tags=["service"])
def health(response: Response) -> dict[str, Any]:
    predictor = get_predictor()
    problem = db.database_problem()
    if problem:
        response.status_code = 503
    return {"status": "degraded" if problem else "ok", "version": __version__, "model_version": predictor.version,
            "database": problem or "ok",
            "llm_agent": config.llm_available(), "llm_backend": config.llm_backend(),
            "n8n": bool(config.N8N_WEBHOOK_URL)}


@app.get("/meta", tags=["service"])
def meta() -> dict[str, Any]:
    card = get_predictor().card
    return {"model": {k: card[k] for k in ("version", "model_title", "trained_at", "test_metrics", "data")},
            "categories": card["categories"], "numeric_ranges": card["numeric_ranges"]}


@app.post("/predict", tags=["ml"], summary="Оценка рыночной цены + вердикт + SHAP-объяснение")
def predict(req: ValuationRequest) -> dict[str, Any]:
    return _valuate(req, source="api")


@app.post("/predict/batch", tags=["ml"], summary="Пакетная оценка (без объяснений)")
def predict_batch(req: BatchRequest) -> list[dict[str, Any]]:
    predictor = get_predictor()
    rows = []
    for item in req.cars:
        try:
            car, _ = predictor.normalize_car(item.model_dump(exclude={"asking_price_eur", "explain"}))
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        rows.append({**car, "price_eur": item.asking_price_eur})
    df = pd.DataFrame(rows)
    # вердикт считается, только если цена продавца указана для всех автомобилей пакета
    out = predictor.valuate_frame(df, asking_col="price_eur" if df["price_eur"].notna().all() else None)
    out = out.rename(columns={"price_eur": "asking_price_eur"})
    return out.astype(object).where(pd.notna(out), None).to_dict(orient="records")


@app.get("/listings/search", tags=["data"], summary="Подбор объявлений из БД с оценкой выгодности")
def search(budget_max_eur: float | None = None, budget_min_eur: float | None = None,
           make: list[str] | None = Query(None), model: str | None = None, style: list[str] | None = Query(None),
           fuel_type: list[str] | None = Query(None), transmission: str | None = None,
           year_min: int | None = None, year_max: int | None = None, max_distance_km: float | None = None,
           sort_by: Literal["deal", "price", "year", "distance"] = "deal", limit: int = Query(10, ge=1, le=50)):
    return ToolBox().search_listings(budget_max_eur=budget_max_eur, budget_min_eur=budget_min_eur, makes=make,
                                     model=model, body_styles=style, fuel_types=fuel_type, transmission=transmission,
                                     year_min=year_min, year_max=year_max, max_distance_km=max_distance_km,
                                     sort_by=sort_by, limit=min(limit, 20))


@app.get("/deals/top", tags=["data"], summary="Самые выгодные объявления (для ежедневного дайджеста в n8n)")
def top_deals(limit: int = Query(10, ge=1, le=50), min_score: float = 1.0, budget_max_eur: float | None = None):
    rows, total = db.search_listings(budget_max=budget_max_eur, verdicts=["below_market"], order_by="deal", limit=200)
    rows = rows[rows["deal_score"] >= min_score].head(limit)
    return {"total_below_market": total, "count": len(rows),
            "deals": rows.astype(object).where(pd.notna(rows), None).to_dict(orient="records")}


@app.get("/market/stats", tags=["data"])
def market_stats(make: str, model: str | None = None, year_min: int | None = None, year_max: int | None = None):
    return ToolBox().get_market_stats(make=make, model=model, year_min=year_min, year_max=year_max)


@app.post("/agent/run", tags=["agent"], summary="Запуск AI-агента (Claude, локальная модель или офлайн-режим)")
def agent_run(req: AgentRunRequest) -> dict[str, Any]:
    request = AgentRequest(text=req.text, task=req.task, car=req.car.model_dump() if req.car else None,
                           asking_price_eur=req.asking_price_eur, preferences=req.preferences,
                           request_approval=req.request_approval,
                           client_email=str(req.client_email) if req.client_email else None)
    return run_agent(request, mode=req.mode)


@app.get("/agent/runs", tags=["agent"])
def agent_runs(limit: int = Query(20, ge=1, le=200)):
    runs = db.recent_agent_runs(limit)
    return runs.drop(columns=["trace_json"]).astype(object).where(pd.notna(runs.drop(columns=["trace_json"])), None).to_dict(orient="records")


@app.get("/approvals", tags=["approvals"])
def approvals(status: Literal["pending", "approved", "rejected"] | None = None):
    df = db.list_approvals(status)
    return df.astype(object).where(pd.notna(df), None).to_dict(orient="records")


@app.get("/approvals/{approval_id}", tags=["approvals"])
def approval(approval_id: str):
    row = db.get_approval(approval_id)
    if not row:
        raise HTTPException(status_code=404, detail="Заявка не найдена")
    return row


@app.post("/approvals/{approval_id}/resume-url", tags=["approvals"],
          summary="n8n регистрирует URL продолжения workflow (для кнопок в веб-приложении)")
def register_resume_url(approval_id: str, body: ResumeUrl):
    if not db.update_approval(approval_id, resume_url=body.resume_url, channel="n8n"):
        raise HTTPException(status_code=404, detail="Заявка не найдена")
    return {"ok": True}


@app.post("/approvals/{approval_id}/decision", tags=["approvals"], summary="Решение менеджера (callback из n8n)")
def decide(approval_id: str, body: Decision):
    row = db.get_approval(approval_id)
    if not row:
        raise HTTPException(status_code=404, detail="Заявка не найдена")
    if row["status"] != "pending":
        raise HTTPException(status_code=409, detail=f"Заявка уже обработана: {row['status']}")
    db.update_approval(approval_id, status=body.decision, decided_by=body.decided_by, comment=body.comment)
    return {"ok": True, "approval_id": approval_id, "status": body.decision}


@app.get("/reports/{report_id}", tags=["agent"], response_class=FileResponse)
def report(report_id: str):
    if not re.fullmatch(r"[0-9a-f]{12}", report_id):
        raise HTTPException(status_code=400, detail="Некорректный идентификатор отчёта")
    path = config.GENERATED_REPORTS_DIR / f"{report_id}.html"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Отчёт не найден")
    return FileResponse(path, media_type="text/html")


@app.get("/monitoring/drift", tags=["monitoring"], summary="Дрейф данных и качество модели на новых данных")
def drift(dataset: Literal["holdout", "scenario", "log"] = "holdout"):
    return drift_report(load_reference(), load_current(dataset), get_predictor())

