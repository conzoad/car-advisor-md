"""Объявления из стран Европы: открытый датасет «AutoScout24 Car Listings Dataset» (Kaggle, MIT,
снимок 08.11.2025; 118 тыс. объявлений из Германии, Италии, Нидерландов, Бельгии, Испании, Австрии,
Франции и Люксембурга).

Шаги: загрузка через публичный Kaggle API → выбор нужных колонок (без описаний, VIN, адресов) →
нормализация → проверка качества → компактный parquet в data/raw → таблица eu_listings в БД.

Каналы продажи:
  used   — «Б/у»: подержанные автомобили (частники и дилеры);
  new    — «Офф»: новые автомобили от дилера;
  resale — «Ресейл»: перерегистрированные (Tageszulassung), демонстрационные и годовалые машины,
           которые дилеры перепродают почти новыми.

Запуск: python -m car_advisor.data.europe [--force-download]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from car_advisor import config
from car_advisor.data import database as db

KAGGLE_DATASET = "clkmuhammed/autoscout24-car-listings-dataset"
KAGGLE_DATASET_URL = f"https://www.kaggle.com/datasets/{KAGGLE_DATASET}"
KAGGLE_DOWNLOAD_URL = f"https://www.kaggle.com/api/v1/datasets/download/{KAGGLE_DATASET}"
SNAPSHOT_DATE = "2025-11-08"
SNAPSHOT_YEAR = 2025
EU_PARQUET = config.DATA_DIR / "raw" / "autoscout24_eu_2025.parquet"
EU_META = config.DATA_DIR / "raw" / "SOURCE_EU.json"
EU_QUALITY_JSON = config.REPORTS_DIR / "eu_data_quality.json"

COUNTRIES = {
    "DE": ("Германия", "🇩🇪"), "IT": ("Италия", "🇮🇹"), "NL": ("Нидерланды", "🇳🇱"), "BE": ("Бельгия", "🇧🇪"),
    "ES": ("Испания", "🇪🇸"), "AT": ("Австрия", "🇦🇹"), "FR": ("Франция", "🇫🇷"), "LU": ("Люксембург", "🇱🇺"),
}
CHANNELS = {"used": "Б/у", "new": "Офф (новый у дилера)", "resale": "Ресейл (почти новый)"}
BODY_MAP = {
    "Off-Road/Pick-up": "SUV", "Sedan": "Sedan", "Station wagon": "Universal", "Station wagon/van": "Universal",
    "Coupe": "Coupe", "Convertible": "Cabriolet", "Compact": "Hatchback", "Van": "Minivan", "Other": "Other",
}
COMMERCIAL_BODIES = {"Transporter", "Panel van", "Box", "Flatbed van", "Flatbed+tarpaulin", "Van-high roof"}
USECOLS = [
    "id", "price", "price_tax_deductible", "price_net", "make", "model", "model_version", "mileage_km",
    "registration_date", "production_year", "vehicle_type", "body_type", "power_hp", "transmission", "drive_train",
    "cylinders_volume_cc", "fuel_category", "electric_range_km", "is_used", "is_new", "is_preregistered",
    "had_accident", "nr_prev_owners", "offer_type", "country_code", "city", "latitude", "longitude", "seller_type",
    "envir_standard",
]
# Признаки подключаемого (plug-in) и мягкого (mild) гибрида в названии версии
PLUGIN_PATTERN = re.compile(r"plug|phev|e-hybrid|tfsi ?e\b|\b\d{2,3}e\b|xdrive\d{2}e|recharge|\bgte\b|e-tron hybrid|\bt8\b", re.I)
MILD_PATTERN = re.compile(r"mhev|mild|48 ?v|smart ?hybrid", re.I)

RULES: dict[str, dict[str, str]] = {
    "not_passenger_car": {"title": "Коммерческий транспорт (не легковой автомобиль)", "action": "drop"},
    "missing_values": {"title": "Нет цены, марки, модели, страны или года", "action": "drop"},
    "unknown_offer": {"title": "Неизвестный тип предложения", "action": "drop"},
    "duplicate": {"title": "Повтор объявления", "action": "drop"},
    "price_out_of_range": {"title": "Цена вне диапазона 1 000–1 000 000 €", "action": "drop"},
    "mileage_invalid": {"title": "Пробег не указан или больше 1 000 000 км", "action": "drop"},
    "year_out_of_range": {"title": f"Год вне диапазона {config.MIN_YEAR}–{SNAPSHOT_YEAR + 1}", "action": "drop"},
    "engine_missing": {"title": "Нет объёма двигателя (акциз не рассчитать)", "action": "drop"},
    "electric_engine": {"title": "Объём двигателя у электромобиля (обнулён)", "action": "repair"},
    "power_invalid": {"title": "Мощность вне 40–1 600 л.с. (заменена на пропуск)", "action": "repair"},
    "price_group_outlier": {"title": "Цена отличается от медианы марки/модели/года более чем в 4 раза", "action": "drop"},
}


# ---------- загрузка ----------

def download_raw_csv(target_dir: Path) -> Path:
    """Скачивает архив (~160 МБ) потоково во временную папку и распаковывает CSV."""
    zip_path = target_dir / "as24.zip"
    with requests.get(KAGGLE_DOWNLOAD_URL, stream=True, timeout=120) as response:
        response.raise_for_status()
        with open(zip_path, "wb") as fh:
            for chunk in response.iter_content(chunk_size=1 << 20):
                fh.write(chunk)
    with zipfile.ZipFile(zip_path) as archive:
        name = next(n for n in archive.namelist() if n.endswith(".csv"))
        archive.extract(name, target_dir)
    zip_path.unlink()
    return target_dir / name


def hybrid_kind(fuel_category: pd.Series, version: pd.Series, electric_range: pd.Series) -> pd.Series:
    """Тип гибрида: plugin (есть запас хода на электричестве или признак в названии), mild, full, none."""
    hybrid = fuel_category.isin(["Electric/Gasoline", "Electric/Diesel"])
    text = version.fillna("")
    plugin = hybrid & ((electric_range.fillna(0) > 0) | text.str.contains(PLUGIN_PATTERN))
    mild = hybrid & ~plugin & (text.str.contains(MILD_PATTERN) | (fuel_category == "Electric/Diesel"))
    kind = pd.Series("none", index=fuel_category.index)
    kind[hybrid] = "full"
    kind[mild] = "mild"
    kind[plugin] = "plugin"
    return kind


def normalize(raw: pd.DataFrame) -> pd.DataFrame:
    """Сырые колонки AutoScout24 → единая схема (совместимая с признаками молдавской модели)."""
    df = pd.DataFrame(index=raw.index)
    df["source_id"] = raw["id"].astype(str)
    df["country_code"] = raw["country_code"]
    df["city"] = raw["city"].astype("string").str.strip().str.title()
    df["make"] = raw["make"].astype("string").str.strip()
    df["model"] = raw["model"].astype("string").str.strip()
    df["model_version"] = raw["model_version"].astype("string").str.strip().str.slice(0, 160)
    reg_year = pd.to_numeric(raw["registration_date"].astype("string").str.slice(0, 4), errors="coerce")
    df["year"] = pd.to_numeric(raw["production_year"], errors="coerce").fillna(reg_year)
    df["listing_year"] = SNAPSHOT_YEAR
    df["style"] = raw["body_type"].map(BODY_MAP)
    df["distance_km"] = pd.to_numeric(raw["mileage_km"].astype("string").str.replace(r"[^0-9]", "", regex=True),
                                      errors="coerce")
    df["engine_cc"] = pd.to_numeric(raw["cylinders_volume_cc"], errors="coerce")
    df["power_hp"] = pd.to_numeric(raw["power_hp"], errors="coerce")

    kind = hybrid_kind(raw["fuel_category"], raw["model_version"], pd.to_numeric(raw["electric_range_km"], errors="coerce"))
    fuel = raw["fuel_category"]
    df["engine_base"] = np.select([fuel == "Electric", fuel.isin(["Diesel", "Electric/Diesel"])],
                                  ["electric", "diesel"], default="petrol")
    df["hybrid_kind"] = kind
    df["fuel_type"] = np.select(
        [fuel == "Electric", kind == "plugin", kind == "full", kind == "mild", fuel == "Diesel",
         fuel.isin(["LPG", "CNG"]), fuel == "Gasoline"],
        ["Electric", "Plug-in Hybrid", "Hybrid", "Mild Hybrid", "Diesel", "Metan/Propan", "Petrol"],
        default="Other",
    )
    df["transmission"] = raw["transmission"].replace({"Semi-automatic": "Semi-automatic"})
    df["drive"] = raw["drive_train"].map({"4WD": "4WD", "Front Wheel Drive": "FWD", "Rear Wheel Drive": "RWD"})
    df["channel"] = np.select([raw["is_new"].astype(bool), raw["is_used"].astype(bool)], ["new", "used"], default="resale")
    # новые машины часто ещё не зарегистрированы: год выпуска = год снимка
    df.loc[(df["channel"] == "new") & df["year"].isna(), "year"] = SNAPSHOT_YEAR
    df["seller"] = raw["seller_type"].map({"Dealer": "dealer", "PrivateSeller": "private"})
    df["price_eur"] = pd.to_numeric(raw["price"], errors="coerce")
    deductible = raw["price_tax_deductible"].astype("boolean").fillna(False).astype(bool)
    net = pd.to_numeric(raw["price_net"], errors="coerce")
    df["price_net_eur"] = net.where(deductible & (net > 0) & (net < df["price_eur"]))
    df["vat_deductible"] = df["price_net_eur"].notna().astype(int)
    df["had_accident"] = raw["had_accident"].astype("boolean").fillna(False).astype(int)
    df["prev_owners"] = pd.to_numeric(raw["nr_prev_owners"], errors="coerce")
    df["euro_standard"] = raw["envir_standard"].astype("string").str.slice(0, 16)
    # координаты нужны только для оценки доставки — огрубляем до ~10 км и не показываем
    df["lat"] = pd.to_numeric(raw["latitude"], errors="coerce").round(1)
    df["lon"] = pd.to_numeric(raw["longitude"], errors="coerce").round(1)
    df["_vehicle_type"] = raw["vehicle_type"]
    df["_body_raw"] = raw["body_type"]
    df["_offer_type"] = raw["offer_type"]
    return df


# ---------- качество данных ----------

def run_quality_checks(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    df = df.copy()
    drop = pd.Series(False, index=df.index)
    counts: dict[str, int] = {}

    def drop_rows(mask: pd.Series, rule: str) -> None:
        nonlocal drop
        new = mask.fillna(True) & ~drop
        counts[rule] = int(new.sum())
        drop |= new

    def repair(mask: pd.Series, rule: str) -> pd.Series:
        mask = mask.fillna(False) & ~drop
        counts[rule] = int(mask.sum())
        return mask

    drop_rows((df["_vehicle_type"] != "Car") | df["_body_raw"].isin(COMMERCIAL_BODIES), "not_passenger_car")
    drop_rows(df[["price_eur", "make", "model", "country_code", "year"]].isna().any(axis=1), "missing_values")
    drop_rows(df["_offer_type"] == "A", "unknown_offer")
    drop_rows(df.duplicated(subset=["make", "model", "model_version", "distance_km", "price_eur", "year", "city"]),
              "duplicate")
    drop_rows(~df["price_eur"].between(1_000, 1_000_000), "price_out_of_range")
    drop_rows(df["distance_km"].isna() | (df["distance_km"] > 1_000_000), "mileage_invalid")
    drop_rows(~df["year"].between(config.MIN_YEAR, SNAPSHOT_YEAR + 1), "year_out_of_range")
    ice = df["engine_base"] != "electric"
    drop_rows(ice & ~df["engine_cc"].between(500, 8_500), "engine_missing")

    ev = repair((df["engine_base"] == "electric") & (df["engine_cc"].fillna(0) != 0), "electric_engine")
    df.loc[ev, "engine_cc"] = 0.0
    df.loc[df["engine_base"] == "electric", "engine_cc"] = 0.0
    bad_power = repair(df["power_hp"].notna() & ~df["power_hp"].between(40, 1_600), "power_invalid")
    df.loc[bad_power, "power_hp"] = np.nan

    kept = df[~drop]
    log_price = np.log(kept["price_eur"])
    groups = log_price.groupby([kept["make"], kept["model"], kept["year"], kept["channel"]])
    ratio = np.exp(log_price - groups.transform("median"))
    outlier = pd.Series(False, index=df.index)
    outlier.loc[kept.index] = (groups.transform("size") >= 5) & ((ratio > 4) | (ratio < 0.25))
    drop_rows(outlier, "price_group_outlier")

    clean = df[~drop].drop(columns=["_vehicle_type", "_body_raw", "_offer_type"]).reset_index(drop=True)
    clean["year"] = clean["year"].astype(int)
    clean.insert(0, "id", range(1, len(clean) + 1))
    report = {
        "source": KAGGLE_DATASET_URL, "snapshot": SNAPSHOT_DATE,
        "rows_raw": int(len(df)), "rows_clean": int(len(clean)), "rows_dropped": int(drop.sum()),
        "rules": [{"code": c, "title": m["title"], "action": m["action"], "count": counts.get(c, 0)} for c, m in RULES.items()],
        "countries": clean["country_code"].value_counts().to_dict(),
        "channels": clean["channel"].value_counts().to_dict(),
        "fuel_types": clean["fuel_type"].value_counts().to_dict(),
    }
    return clean, report


def load_eu_dataset(force_download: bool = False) -> pd.DataFrame:
    """Нормализованные объявления (из компактного parquet; при отсутствии — загрузка с Kaggle)."""
    if EU_PARQUET.exists() and not force_download:
        return pd.read_parquet(EU_PARQUET)
    with tempfile.TemporaryDirectory() as tmp:
        csv_path = download_raw_csv(Path(tmp))
        digest = hashlib.sha256(csv_path.read_bytes()).hexdigest()
        raw = pd.read_csv(csv_path, usecols=USECOLS, low_memory=False)
    df = normalize(raw)
    EU_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(EU_PARQUET, index=False)
    EU_META.write_text(json.dumps({
        "dataset": KAGGLE_DATASET, "url": KAGGLE_DATASET_URL, "license": "MIT",
        "citation": "Çelik, M. (2025). AutoScout24 Car Listings Dataset. Kaggle. https://doi.org/10.34740/KAGGLE/DS/8683897",
        "snapshot": SNAPSHOT_DATE, "rows": int(len(raw)), "csv_sha256": digest,
        "kept_columns": USECOLS, "dropped_columns": "description, VIN, street, zip, seller name, ratings, equipment",
        "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force-download", action="store_true")
    args = parser.parse_args()
    raw = load_eu_dataset(force_download=args.force_download)
    clean, report = run_quality_checks(raw)
    engine = db.init_db()
    db.replace_eu_listings(clean, engine)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    EU_QUALITY_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Европа: {report['rows_raw']:,} → {report['rows_clean']:,} объявлений после проверки качества")
    for rule in report["rules"]:
        if rule["count"]:
            print(f"  {rule['title']}: {rule['count']:,}")
    print("  страны:", report["countries"])
    print("  каналы:", report["channels"])


if __name__ == "__main__":
    main()
