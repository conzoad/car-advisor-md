import shutil

import pytest

from car_advisor import config
from car_advisor.data import database as db

requires_model = pytest.mark.skipif(
    not config.MODEL_PATH.exists() or not (config.DATA_DIR / "cars.db").exists(),
    reason="нужны обученная модель и БД: python -m car_advisor.pipeline",
)


@pytest.fixture(autouse=True, scope="session")
def isolated_database(tmp_path_factory):
    """Тесты работают с копией БД: журналы предсказаний и заявки не попадают в рабочую базу."""
    source = config.DATA_DIR / "cars.db"
    tmp = tmp_path_factory.mktemp("db") / "cars.db"
    for suffix in ("", "-wal", "-shm"):  # в режиме WAL свежие данные могут быть ещё в журнале
        if source.with_name(source.name + suffix).exists():
            shutil.copy(source.with_name(source.name + suffix), tmp.with_name(tmp.name + suffix))
    original = config.DATABASE_URL
    config.DATABASE_URL = config._sqlite_url(tmp)
    config.GENERATED_REPORTS_DIR = tmp.parent / "reports"
    config.N8N_WEBHOOK_URL = ""
    config.LOCAL_LLM_URL = ""  # тесты не обращаются к настоящему llama-server
    db.get_engine.cache_clear()
    db.init_db()
    yield
    config.DATABASE_URL = original
    db.get_engine.cache_clear()


@pytest.fixture
def offline_integrations(monkeypatch):
    """Подменяет внешние API (NHTSA, НБМ), чтобы тесты не зависели от сети."""
    from car_advisor.integrations import bnm, nhtsa

    monkeypatch.setattr(nhtsa, "check_recalls", lambda make, model, year: {
        "available": True, "found": True, "make": make, "model": model, "year": year, "nhtsa_models": [model.upper()],
        "recalls_count": 2, "complaints_count": 10, "top_complaint_components": ["ENGINE"], "recalls": []})
    monkeypatch.setattr(bnm, "convert_from_eur", lambda amount, to_currency="MDL": {
        "available": True, "date": "2026-01-01", "amount_eur": amount, "currency": to_currency, "rate": 20.0,
        "amount": amount * 20.0})
