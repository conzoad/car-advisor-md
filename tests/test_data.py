import numpy as np
import pandas as pd

from car_advisor.data.quality import run_quality_checks, split_holdout, vehicle_group_key
from car_advisor.ml.features import FeatureBuilder, format_feature_value


def make_raw() -> pd.DataFrame:
    base = {"make": "Toyota", "model": "Corolla", "year": 2012, "style": "Sedan", "distance_km": 150_000.0,
            "engine_cc": 1600.0, "fuel_type": "Petrol", "transmission": "Manual", "price_eur": 7000.0}
    rows = [dict(base, price_eur=p) for p in (6800, 7000, 7100, 7300, 6900)]      # нормальная группа
    rows += [dict(base, price_eur=70_000)]                                         # цена в 10 раз выше группы
    rows += [dict(base, price_eur=6800)]                                           # точный дубликат
    rows += [dict(base, year=1900)]                                                # заглушка года
    rows += [dict(base, price_eur=1)]                                              # заглушка цены
    rows += [dict(base, distance_km=100_000_000)]                                  # невозможный пробег
    rows += [dict(base, distance_km=1)]                                            # пробег-заглушка у старого авто
    rows += [dict(base, model="Auris", engine_cc=200)]                             # литры × 100
    rows += [dict(base, model="Leaf", fuel_type="Electric", engine_cc=367)]        # объём у электромобиля
    df = pd.DataFrame(rows)
    df.insert(0, "id", range(1, len(df) + 1))
    return df


def test_quality_rules_drop_and_repair():
    result = run_quality_checks(make_raw())
    counts = {r["code"]: r["count"] for r in result.report["rules"]}
    assert counts["duplicate"] == 1
    assert counts["year_out_of_range"] == 1
    assert counts["price_out_of_range"] == 1
    assert counts["mileage_out_of_range"] == 1
    assert counts["placeholder_mileage"] == 1
    assert counts["price_group_outlier"] == 1
    assert counts["engine_unit_error"] == 1 and counts["electric_engine"] == 1

    clean = result.clean.set_index("model")
    assert clean.loc["Auris", "engine_cc"] == 2000
    assert clean.loc["Leaf", "engine_cc"] == 0
    assert len(result.clean) == 7
    assert (result.clean["listing_year"] == 2021).all()


def test_feature_builder_age_and_intensity():
    X = pd.DataFrame([{"make": "BMW", "model": "X5", "year": 2011, "style": "SUV", "distance_km": 220_000,
                       "engine_cc": 3000, "fuel_type": "Diesel", "transmission": "Automatic", "listing_year": 2021}])
    out = FeatureBuilder().transform(X)
    assert out.loc[0, "age"] == 10
    assert out.loc[0, "model"] == "BMW X5"
    assert np.isclose(out.loc[0, "km_per_year"], 20_000)
    # без listing_year возраст считается от года среза данных (2021)
    assert FeatureBuilder().transform(X.drop(columns="listing_year")).loc[0, "age"] == 10


def test_feature_value_formatting():
    assert format_feature_value("age", 9) == "9\u00a0лет"
    assert format_feature_value("age", 3) == "3\u00a0года"
    assert format_feature_value("age", 21) == "21\u00a0год"
    assert format_feature_value("engine_cc", 0) == "электро"
    assert format_feature_value("engine_cc", 1998) == "2.0 л"
    assert format_feature_value("distance_km", 230_000) == "230\u00a0000\u00a0км"


def test_post_repair_duplicates_dropped_and_group_holdout_disjoint():
    base = {"make": "Toyota", "model": "Auris", "year": 2015, "style": "Hatchback", "distance_km": 120_000.0,
            "engine_cc": 2000.0, "fuel_type": "Diesel", "transmission": "Manual", "price_eur": 9500.0}
    rows = [dict(base), dict(base, engine_cc=200.0)]  # после 200 → 2000 становится точным дубликатом
    # добавим ещё 10 групп с двумя ценами каждая для проверки группового разбиения holdout
    for i in range(10):
        g = dict(base, model=f"M{i}", distance_km=100_000.0 + i * 1000.0)
        rows.append(dict(g, price_eur=9000.0))
        rows.append(dict(g, price_eur=9400.0))
    df = pd.DataFrame(rows)
    df.insert(0, "id", range(1, len(df) + 1))

    res = run_quality_checks(df)
    assert res.clean.duplicated(subset=["make", "model", "year", "style", "distance_km", "engine_cc", "fuel_type", "transmission", "price_eur"]).sum() == 0
    assert len(res.clean) == 21  # 1 (Auris) + 20 (10 групп по 2 цены)

    market, holdout = split_holdout(res.clean, share=0.2)
    overlap = set(vehicle_group_key(market)) & set(vehicle_group_key(holdout))
    assert len(overlap) == 0
