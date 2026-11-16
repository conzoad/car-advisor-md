"""Слой базы данных (SQLAlchemy Core): SQLite по умолчанию, PostgreSQL через DATABASE_URL.

Таблицы:
  listings_raw     — сырые объявления в том виде, в каком пришли из источника;
  listings         — очищенные объявления + «справедливая» цена модели (out-of-fold) и вердикт;
  eu_listings      — объявления из стран ЕС (AutoScout24, 2025): рейтинг цены, растаможка, доставка;
  quality_issues   — журнал проблем качества данных (что удалено/исправлено и почему);
  predictions_log  — журнал оценок из веб-приложения/API (основа мониторинга дрейфа);
  agent_runs       — запуски AI-агента: запрос, трассировка инструментов, рекомендация;
  approvals        — заявки на согласование (human-in-the-loop через n8n или в приложении).

Запуск: python -m car_advisor.data.database  (создать таблицы и загрузить сырые данные)
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from functools import lru_cache
from typing import Any

import pandas as pd
from sqlalchemy import (
    Column, DateTime, Float, Index, Integer, MetaData, String, Table, Text,
    bindparam, create_engine, delete, event, func, insert, select, update,
)
from sqlalchemy.engine import Engine, make_url

from car_advisor import config

metadata = MetaData()

LISTING_COLUMNS = [
    "make", "model", "year", "style", "distance_km", "engine_cc",
    "fuel_type", "transmission", "price_eur",
]
RAW_RENAME = {
    "Make": "make", "Model": "model", "Year": "year", "Style": "style",
    "Distance": "distance_km", "Engine_capacity(cm3)": "engine_cc",
    "Fuel_type": "fuel_type", "Transmission": "transmission", "Price(euro)": "price_eur",
}
VALUATION_COLUMNS = [
    "fair_price_eur", "price_low50", "price_high50", "price_low90", "price_high90", "deal_pct", "deal_score", "verdict",
]


def _car_columns() -> list[Column]:
    return [
        Column("make", String(64), nullable=False),
        Column("model", String(128), nullable=False),
        Column("year", Integer, nullable=False),
        Column("style", String(32)),
        Column("distance_km", Float),
        Column("engine_cc", Float),
        Column("fuel_type", String(32)),
        Column("transmission", String(32)),
    ]


listings_raw = Table(
    "listings_raw", metadata,
    Column("id", Integer, primary_key=True, autoincrement=False),
    *_car_columns(),
    Column("price_eur", Float),
    Column("loaded_at", DateTime),
)

listings = Table(
    "listings", metadata,
    Column("id", Integer, primary_key=True, autoincrement=False),
    *_car_columns(),
    Column("price_eur", Float, nullable=False),
    Column("listing_year", Integer, nullable=False),
    Column("fair_price_eur", Float),
    Column("price_low50", Float),
    Column("price_high50", Float),
    Column("price_low90", Float),
    Column("price_high90", Float),
    Column("deal_pct", Float),
    Column("deal_score", Float),
    Column("verdict", String(32)),
    Index("ix_listings_make_model", "make", "model"),
    Index("ix_listings_price", "price_eur"),
)

eu_listings = Table(
    "eu_listings", metadata,
    Column("id", Integer, primary_key=True, autoincrement=False),
    Column("source_id", String(40), nullable=False),
    Column("country_code", String(2), nullable=False),
    Column("city", String(80)),
    Column("make", String(64), nullable=False),
    Column("model", String(128), nullable=False),
    Column("model_version", String(160)),
    Column("year", Integer, nullable=False),
    Column("listing_year", Integer, nullable=False),
    Column("style", String(32)),
    Column("distance_km", Float),
    Column("engine_cc", Float),
    Column("power_hp", Float),
    Column("fuel_type", String(32)),
    Column("engine_base", String(16)),
    Column("hybrid_kind", String(16)),
    Column("transmission", String(32)),
    Column("drive", String(16)),
    Column("channel", String(16), nullable=False),
    Column("seller", String(16)),
    Column("price_eur", Float, nullable=False),
    Column("price_net_eur", Float),
    Column("vat_deductible", Integer),
    Column("had_accident", Integer),
    Column("prev_owners", Float),
    Column("euro_standard", String(16)),
    Column("lat", Float),
    Column("lon", Float),
    Column("fair_price_eur", Float),
    Column("price_low50", Float),
    Column("price_high50", Float),
    Column("price_low90", Float),
    Column("price_high90", Float),
    Column("deal_pct", Float),
    Column("deal_score", Float),
    Column("verdict", String(32)),
    Column("customs_eur", Float),
    Column("delivery_eur", Float),
    Column("total_md_eur", Float),
    Index("ix_eu_country_channel", "country_code", "channel"),
    Index("ix_eu_make_model", "make", "model"),
    Index("ix_eu_total", "total_md_eur"),
)

quality_issues = Table(
    "quality_issues", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("raw_id", Integer, index=True),
    Column("rule", String(64), nullable=False),
    Column("action", String(16), nullable=False),
    Column("details", Text),
)

predictions_log = Table(
    "predictions_log", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("created_at", DateTime, nullable=False),
    Column("source", String(16), nullable=False),
    *_car_columns(),
    Column("listing_year", Integer),
    Column("asking_price_eur", Float),
    Column("fair_price_eur", Float, nullable=False),
    Column("verdict", String(32)),
    Column("model_version", String(64)),
)

agent_runs = Table(
    "agent_runs", metadata,
    Column("id", String(36), primary_key=True),
    Column("created_at", DateTime, nullable=False),
    Column("mode", String(16), nullable=False),
    Column("request", Text, nullable=False),
    Column("action", String(32)),
    Column("summary", Text),
    Column("result_json", Text),
    Column("trace_json", Text),
)

approvals = Table(
    "approvals", metadata,
    Column("id", String(36), primary_key=True),
    Column("created_at", DateTime, nullable=False),
    Column("updated_at", DateTime, nullable=False),
    Column("agent_run_id", String(36)),
    Column("action", String(32), nullable=False),
    Column("summary", Text, nullable=False),
    Column("payload_json", Text),
    Column("status", String(16), nullable=False),
    Column("channel", String(16), nullable=False),
    Column("resume_url", Text),
    Column("decided_by", String(128)),
    Column("comment", Text),
)


def _now() -> datetime:
    return datetime.now().replace(microsecond=0)


class DatabaseUnavailable(RuntimeError):
    """БД недоступна по причине, которую можно объяснить человеку (например, не установлен драйвер)."""


def safe_database_url() -> str:
    """DATABASE_URL без пароля — для сообщений об ошибках."""
    try:
        return make_url(config.DATABASE_URL).render_as_string(hide_password=True)
    except Exception:  # noqa: BLE001 — некорректный URL не должен ломать сообщение об ошибке
        return "<некорректный DATABASE_URL>"


def describe_db_error(exc: BaseException) -> str:
    """Короткое описание ошибки БД для веб-приложения и API (без traceback)."""
    if isinstance(exc, DatabaseUnavailable):
        return str(exc)
    message = str(getattr(exc, "orig", None) or exc).splitlines()[0][:200]
    return f"{message} (DATABASE_URL: {safe_database_url()})"


@lru_cache(maxsize=4)
def get_engine(url: str | None = None) -> Engine:
    try:
        engine = create_engine(url or config.DATABASE_URL, future=True)
    except ModuleNotFoundError as exc:
        raise DatabaseUnavailable(
            f"не установлен драйвер БД «{exc.name}» (DATABASE_URL: {safe_database_url()}); "
            "для PostgreSQL: pip install \"psycopg[binary]\" и адрес вида postgresql+psycopg://…") from exc
    if engine.dialect.name == "sqlite":
        @event.listens_for(engine, "connect")
        def _sqlite_pragmas(dbapi_conn, _record):  # WAL: приложение и API пишут в БД параллельно
            cursor = dbapi_conn.cursor()
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA busy_timeout=5000")
            cursor.close()
    return engine


def database_problem(engine: Engine | None = None) -> str | None:
    """None, если БД доступна и в ней есть объявления; иначе описание проблемы для человека."""
    try:
        engine = engine or get_engine()
        with engine.connect() as conn:
            rows = conn.execute(select(func.count()).select_from(listings)).scalar_one()
    except Exception as exc:  # noqa: BLE001 — любая ошибка подключения или схемы
        return describe_db_error(exc)
    return None if rows else "таблица listings пуста — выполните make pipeline"


def init_db(engine: Engine | None = None) -> Engine:
    engine = engine or get_engine()
    if engine.dialect.name == "sqlite":
        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    metadata.create_all(engine)
    return engine


def _records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """DataFrame → список словарей с нативными типами Python (NaN → None)."""
    clean = df.astype(object).where(pd.notna(df), None)
    return clean.to_dict(orient="records")


def _replace_table(table: Table, df: pd.DataFrame, engine: Engine | None = None) -> None:
    engine = engine or get_engine()
    columns = [c.name for c in table.columns if c.name in df.columns]
    with engine.begin() as conn:
        conn.execute(delete(table))
        if len(df):
            conn.execute(insert(table), _records(df[columns]))


# ---------- Сырые и очищенные объявления ----------

def load_raw_listings(raw: pd.DataFrame, engine: Engine | None = None) -> int:
    """Загружает исходный CSV в listings_raw (id = номер строки в файле)."""
    df = raw.rename(columns=RAW_RENAME)[LISTING_COLUMNS].copy()
    df.insert(0, "id", range(1, len(df) + 1))
    df["loaded_at"] = _now()
    _replace_table(listings_raw, df, engine)
    return len(df)


def read_table(name: str, engine: Engine | None = None) -> pd.DataFrame:
    engine = engine or get_engine()
    table = metadata.tables[name]
    with engine.connect() as conn:
        return pd.read_sql(select(table), conn)


def replace_listings(clean: pd.DataFrame, engine: Engine | None = None) -> None:
    _replace_table(listings, clean, engine)


def replace_eu_listings(df: pd.DataFrame, engine: Engine | None = None) -> None:
    _replace_table(eu_listings, df, engine)


def replace_quality_issues(issues: pd.DataFrame, engine: Engine | None = None) -> None:
    _replace_table(quality_issues, issues, engine)


def update_listing_valuations(valuations: pd.DataFrame, engine: Engine | None = None) -> None:
    """Записывает оценки модели (id + VALUATION_COLUMNS) в таблицу listings."""
    engine = engine or get_engine()
    rows = _records(valuations[["id", *VALUATION_COLUMNS]].rename(columns={"id": "_id"}))
    stmt = update(listings).where(listings.c.id == bindparam("_id")).values(
        **{col: bindparam(col) for col in VALUATION_COLUMNS}
    )
    with engine.begin() as conn:
        conn.execute(stmt, rows)


# ---------- Поиск и статистика рынка ----------

def search_listings(
    *,
    budget_min: float | None = None,
    budget_max: float | None = None,
    makes: list[str] | None = None,
    model: str | None = None,
    styles: list[str] | None = None,
    fuel_types: list[str] | None = None,
    transmission: str | None = None,
    year_min: int | None = None,
    year_max: int | None = None,
    max_distance_km: float | None = None,
    verdicts: list[str] | None = None,
    order_by: str = "deal",
    limit: int = 20,
    engine: Engine | None = None,
) -> tuple[pd.DataFrame, int]:
    """Фильтрует объявления в БД. Возвращает (top-N строк, общее число найденных)."""
    engine = engine or get_engine()
    t = listings
    conditions = []
    if budget_min is not None:
        conditions.append(t.c.price_eur >= budget_min)
    if budget_max is not None:
        conditions.append(t.c.price_eur <= budget_max)
    if makes:
        conditions.append(t.c.make.in_(makes))
    if model:
        conditions.append(t.c.model == model)
    if styles:
        conditions.append(t.c.style.in_(styles))
    if fuel_types:
        conditions.append(t.c.fuel_type.in_(fuel_types))
    if transmission:
        conditions.append(t.c.transmission == transmission)
    if year_min is not None:
        conditions.append(t.c.year >= year_min)
    if year_max is not None:
        conditions.append(t.c.year <= year_max)
    if max_distance_km is not None:
        conditions.append(t.c.distance_km <= max_distance_km)
    if verdicts:
        conditions.append(t.c.verdict.in_(verdicts))

    order = {  # deal: выгода в единицах типичного разброса цен сегмента (см. ml/predict.py::deal_score)
        "deal": t.c.deal_score.desc(),
        "price": t.c.price_eur.asc(),
        "year": t.c.year.desc(),
        "distance": t.c.distance_km.asc(),
    }.get(order_by, t.c.deal_pct.desc())

    with engine.connect() as conn:
        total = conn.execute(select(func.count()).select_from(t).where(*conditions)).scalar_one()
        df = pd.read_sql(select(t).where(*conditions).order_by(order, t.c.id).limit(limit), conn)
    return df, int(total)


def market_slice(
    make: str,
    model: str | None = None,
    year_min: int | None = None,
    year_max: int | None = None,
    engine: Engine | None = None,
) -> pd.DataFrame:
    engine = engine or get_engine()
    t = listings
    conditions = [t.c.make == make]
    if model:
        conditions.append(t.c.model == model)
    if year_min is not None:
        conditions.append(t.c.year >= year_min)
    if year_max is not None:
        conditions.append(t.c.year <= year_max)
    with engine.connect() as conn:
        return pd.read_sql(select(t).where(*conditions), conn)


# ---------- Журналы: предсказания, агент ----------

def log_prediction(car: dict[str, Any], fair_price: float, verdict: str | None, asking_price: float | None,
                   source: str, model_version: str, engine: Engine | None = None) -> None:
    engine = engine or get_engine()
    row = {k: car.get(k) for k in ["make", "model", "year", "style", "distance_km", "engine_cc",
                                    "fuel_type", "transmission", "listing_year"]}
    row.update(created_at=_now(), source=source, asking_price_eur=asking_price,
               fair_price_eur=float(fair_price), verdict=verdict, model_version=model_version)
    with engine.begin() as conn:
        conn.execute(insert(predictions_log), [row])


def save_agent_run(run_id: str, mode: str, request: str, result: dict[str, Any] | None,
                   trace: list[dict[str, Any]], engine: Engine | None = None) -> None:
    engine = engine or get_engine()
    result = result or {}
    with engine.begin() as conn:
        conn.execute(insert(agent_runs), [{
            "id": run_id, "created_at": _now(), "mode": mode, "request": request,
            "action": result.get("action"), "summary": result.get("summary"),
            "result_json": json.dumps(result, ensure_ascii=False, default=str),
            "trace_json": json.dumps(trace, ensure_ascii=False, default=str),
        }])


def recent_agent_runs(limit: int = 20, engine: Engine | None = None) -> pd.DataFrame:
    engine = engine or get_engine()
    with engine.connect() as conn:
        return pd.read_sql(select(agent_runs).order_by(agent_runs.c.created_at.desc()).limit(limit), conn)


# ---------- Согласования (human-in-the-loop) ----------

def create_approval(action: str, summary: str, payload: dict[str, Any], channel: str,
                    agent_run_id: str | None = None, approval_id: str | None = None,
                    engine: Engine | None = None) -> str:
    engine = engine or get_engine()
    approval_id = approval_id or str(uuid.uuid4())
    now = _now()
    with engine.begin() as conn:
        conn.execute(insert(approvals), [{
            "id": approval_id, "created_at": now, "updated_at": now, "agent_run_id": agent_run_id,
            "action": action, "summary": summary,
            "payload_json": json.dumps(payload, ensure_ascii=False, default=str),
            "status": "pending", "channel": channel,
        }])
    return approval_id


def get_approval(approval_id: str, engine: Engine | None = None) -> dict[str, Any] | None:
    engine = engine or get_engine()
    with engine.connect() as conn:
        row = conn.execute(select(approvals).where(approvals.c.id == approval_id)).mappings().first()
    return dict(row) if row else None


def list_approvals(status: str | None = None, limit: int = 50, engine: Engine | None = None) -> pd.DataFrame:
    engine = engine or get_engine()
    stmt = select(approvals).order_by(approvals.c.created_at.desc()).limit(limit)
    if status:
        stmt = stmt.where(approvals.c.status == status)
    with engine.connect() as conn:
        return pd.read_sql(stmt, conn)


def update_approval(approval_id: str, engine: Engine | None = None, **values: Any) -> bool:
    engine = engine or get_engine()
    values["updated_at"] = _now()
    with engine.begin() as conn:
        result = conn.execute(update(approvals).where(approvals.c.id == approval_id).values(**values))
    return result.rowcount > 0


def main() -> None:
    from car_advisor.data.download import download_dataset

    raw = download_dataset()
    engine = init_db()
    n = load_raw_listings(raw, engine)
    print(f"БД: {engine.url.render_as_string(hide_password=True)} — загружено {n:,} сырых объявлений в listings_raw")


if __name__ == "__main__":
    main()
