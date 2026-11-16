import numpy as np
import pandas as pd
import pytest

from car_advisor.monitoring.drift import psi_categorical, psi_numeric
from tests.conftest import requires_model

CAR = {"make": "Skoda", "model": "Octavia", "year": 2016, "style": "Universal", "distance_km": 190_000,
       "engine_cc": 1600, "fuel_type": "Diesel", "transmission": "Manual"}


def test_psi_detects_shift():
    rng = np.random.default_rng(0)
    ref = pd.Series(rng.normal(0, 1, 5000))
    assert psi_numeric(ref, pd.Series(rng.normal(0, 1, 5000))) < 0.02
    assert psi_numeric(ref, pd.Series(rng.normal(1, 1, 5000))) > 0.25
    cats = pd.Series(["a"] * 70 + ["b"] * 30)
    assert psi_categorical(cats, cats) < 1e-6
    assert psi_categorical(cats, pd.Series(["a"] * 30 + ["b"] * 70)) > 0.25


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from car_advisor.api.main import app
    return TestClient(app)


@requires_model
def test_predict_endpoint(client):
    response = client.post("/predict", json={**CAR, "asking_price_eur": 12_000})
    assert response.status_code == 200
    body = response.json()
    assert body["fair_price_eur"] > 0 and body["verdict"] and body["explanation"]["factors"]
    assert client.post("/predict", json={**CAR, "style": "Spaceship"}).status_code == 422
    assert client.post("/predict", json={**CAR, "year": 1800}).status_code == 422


@requires_model
def test_search_and_deals(client):
    found = client.get("/listings/search", params={"budget_max_eur": 8000, "style": "Universal", "limit": 5}).json()
    assert found["total_found"] > 0 and len(found["listings"]) <= 5
    assert all(x["price_eur"] <= 8000 for x in found["listings"])
    deals = client.get("/deals/top", params={"limit": 3}).json()
    assert deals["count"] <= 3 and all(d["verdict"] == "below_market" for d in deals["deals"])


@requires_model
def test_approval_callback_flow(client, offline_integrations):
    run = client.post("/agent/run", json={"task": "evaluate", "car": CAR, "asking_price_eur": 14_900,
                                          "request_approval": True, "mode": "offline"}).json()
    approval_id = run["approval"]["approval_id"]
    assert client.post(f"/approvals/{approval_id}/resume-url", json={"resume_url": "http://n8n/webhook-waiting/1"}).json()["ok"]
    decided = client.post(f"/approvals/{approval_id}/decision", json={"decision": "approved", "decided_by": "test"})
    assert decided.json()["status"] == "approved"
    assert client.post(f"/approvals/{approval_id}/decision", json={"decision": "rejected"}).status_code == 409
    report_id = run["report"]["report_id"]
    assert client.get(f"/reports/{report_id}").status_code == 200
    assert client.get("/reports/not-a-report").status_code == 400


@requires_model
def test_drift_report_statuses():
    from car_advisor.ml.predict import get_predictor
    from car_advisor.monitoring.drift import drift_report, load_current, load_reference

    reference = load_reference()
    assert drift_report(reference, load_current("holdout"), get_predictor())["status"] == "stable"
    scenario = drift_report(reference, load_current("scenario"), get_predictor())
    assert scenario["status"] == "retrain" and "Топливо" in scenario["drifted_features"]
