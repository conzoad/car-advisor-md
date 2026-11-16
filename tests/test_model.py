import numpy as np
import pytest

from car_advisor.ml.predict import classify_deal, get_predictor
from tests.conftest import requires_model

CAR = {"make": "Volkswagen", "model": "Passat", "year": 2014, "style": "Universal", "distance_km": 210_000,
       "engine_cc": 2000, "fuel_type": "Diesel", "transmission": "Automatic"}


def test_classify_deal_thresholds():
    bounds = {"low90": np.array([80.0]), "low50": np.array([90.0]), "high50": np.array([110.0]), "high90": np.array([130.0])}
    verdicts = [str(classify_deal(np.array([x]), bounds)[0]) for x in (70, 85, 100, 120, 150)]
    assert verdicts == ["suspiciously_cheap", "below_market", "fair", "above_market", "overpriced"]


@requires_model
def test_valuation_is_consistent():
    result = get_predictor().valuate(CAR, asking_price=30_000)
    fair = result["fair_price_eur"]
    lo90, lo50 = result["range90_eur"][0], result["range50_eur"][0]
    hi50, hi90 = result["range50_eur"][1], result["range90_eur"][1]
    assert lo90 < lo50 < fair < hi50 < hi90
    assert result["verdict"] == "overpriced"
    assert result["deal_pct"] < 0


@requires_model
def test_shap_explanation_is_additive():
    """Сумма вкладов признаков в евро = оценка − базовая цена (точная декомпозиция)."""
    result = get_predictor().valuate(CAR, explain=True, top_k=None)
    exp = result["explanation"]
    total = exp["base_price_eur"] + sum(f["effect_eur"] for f in exp["factors"])
    assert total == pytest.approx(result["fair_price_eur"], abs=2)
    assert {f["feature"] for f in exp["factors"]} >= {"age", "make", "model", "distance_km"}


@requires_model
def test_input_normalization():
    predictor = get_predictor()
    car, warnings = predictor.normalize_car({**CAR, "make": "vw", "model": "passat", "fuel_type": "diesel"})
    assert (car["make"], car["model"], car["fuel_type"]) == ("Volkswagen", "Passat", "Diesel")
    assert warnings == []
    car, warnings = predictor.normalize_car({**CAR, "make": "Mercedes-Benz", "model": "E-Class"})
    assert (car["make"], car["model"]) == ("Mercedes", "E Class")
    _, warnings = predictor.normalize_car({**CAR, "model": "Nonexistent 3000"})
    assert any("не встречается" in w for w in warnings)
    with pytest.raises(ValueError):
        predictor.normalize_car({**CAR, "style": "Spaceship"})
