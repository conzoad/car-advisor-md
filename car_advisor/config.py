"""Центральная конфигурация проекта: пути, источники данных, параметры моделей и интеграций."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv
from sqlalchemy.engine import URL

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

# --- Пути ---
DATA_DIR = ROOT / "data"
RAW_CSV = DATA_DIR / "raw" / "cars_moldova.csv"
RAW_META = DATA_DIR / "raw" / "SOURCE.json"
NEW_LISTINGS_CSV = DATA_DIR / "new" / "new_listings_holdout.csv"
DRIFT_SCENARIO_CSV = DATA_DIR / "new" / "drift_scenario_2026.csv"
MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "price_model.joblib"
MODEL_CARD_PATH = MODELS_DIR / "model_card.json"
SHAP_SAMPLE_PATH = MODELS_DIR / "shap_sample.parquet"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
GENERATED_REPORTS_DIR = REPORTS_DIR / "generated"
QUALITY_REPORT_JSON = REPORTS_DIR / "data_quality.json"
QUALITY_REPORT_MD = REPORTS_DIR / "data_quality.md"

# --- Источник данных (Kaggle, лицензия CC0) ---
KAGGLE_DATASET = "alexandrududa/cars-moldova"
KAGGLE_DATASET_URL = f"https://www.kaggle.com/datasets/{KAGGLE_DATASET}"
KAGGLE_DOWNLOAD_URL = f"https://www.kaggle.com/api/v1/datasets/download/{KAGGLE_DATASET}"

# Объявления собраны с 999.md в 2021 году: возраст авто считается относительно года публикации.
SNAPSHOT_YEAR = 2021
MIN_YEAR = 1980
RANDOM_STATE = 42


def _sqlite_url(path: Path) -> str:
    return URL.create("sqlite", database=str(path)).render_as_string(hide_password=False)


DATABASE_URL = os.getenv("DATABASE_URL") or _sqlite_url(DATA_DIR / "cars.db")
# путь без %-кодирования: SQLAlchemy не раскодирует его и создал бы папку с именем «Proiect%20…»
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI") or "sqlite:///" + str(ROOT / "mlflow.db")
MLFLOW_EXPERIMENT = "car-price-moldova"

# --- AI-агент ---
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-opus-5")
AGENT_EFFORT = os.getenv("AGENT_EFFORT", "high")
AGENT_MAX_ITERATIONS = 12
# Локальная модель вместо Claude: llama-server (llama.cpp) с Anthropic-совместимым /v1/messages,
# например на ПК с видеокартой в домашней сети (scripts/windows/start-llama-server.ps1)
LOCAL_LLM_URL = os.getenv("LOCAL_LLM_URL", "").strip().rstrip("/")
LOCAL_LLM_API_KEY = os.getenv("LOCAL_LLM_API_KEY", "").strip()
LOCAL_LLM_MODEL = os.getenv("LOCAL_LLM_MODEL", "qwen3.6-35b-a3b")

# --- Интеграции ---
N8N_WEBHOOK_URL = os.getenv("N8N_WEBHOOK_URL", "").strip()
# Адрес n8n изнутри сети приложения (Docker: http://n8n:5678) — для ссылок продолжения workflow
N8N_INTERNAL_BASE_URL = os.getenv("N8N_INTERNAL_BASE_URL", "").strip().rstrip("/")
API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")  # не localhost: Node.js (n8n) резолвит его в IPv6 ::1
# Адрес API для ссылок, которые открывает человек (отчёты в письмах); по умолчанию совпадает с API_BASE_URL
PUBLIC_API_URL = (os.getenv("PUBLIC_API_URL") or API_BASE_URL).rstrip("/")
HTTP_TIMEOUT = 15


def llm_backend() -> str | None:
    """Чем работает LLM-агент: локальной моделью (задан LOCAL_LLM_URL), Claude API (задан ключ) или ничем."""
    if LOCAL_LLM_URL:
        return "local"
    if os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN"):
        return "claude"
    return None


def llm_available() -> bool:
    """LLM-режим агента включается, если задан адрес локальной модели или ключ Claude API."""
    return llm_backend() is not None
