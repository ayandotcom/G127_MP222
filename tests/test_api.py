"""API tests with TestClient. A tiny model is fitted here, so no CSV or model file is needed."""
import io
import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app, log
from tiffin.config import load_params
from tiffin.model import feature_columns, make_pipeline

GOOD = {
    "distance_km": 8.5, "tiffins": 40, "handovers": 3, "wait_at_station_min": 12.0,
    "rider_age": 35, "temp_c": 30.0, "transport": "scooter", "route_zone": "Central",
}


@pytest.fixture(scope="module")
def client():
    params = load_params()
    rng = np.random.default_rng(1)
    n = 60
    rows = pd.DataFrame({
        "distance_km": rng.uniform(1, 20, n), "tiffins": rng.integers(5, 60, n),
        "handovers": rng.integers(1, 6, n), "wait_at_station_min": rng.uniform(0, 25, n),
        "rider_age": rng.integers(19, 60, n), "temp_c": rng.uniform(10, 45, n),
        "transport": rng.choice(["bicycle", "local_train", "scooter"], n),
        "route_zone": rng.choice(["Central", "Suburb", "Old City"], n),
    })
    target = 10 + 2 * rows["distance_km"] + 0.5 * rows["tiffins"]
    model = make_pipeline({"kind": "ridge", "alpha": 1.0}, params)
    model.fit(rows[feature_columns(params)], target)
    saved, app.state.model = app.state.model, model
    yield TestClient(app)
    app.state.model = saved


def test_health(client):
    reply = client.get("/health")
    assert reply.status_code == 200
    assert reply.json()["status"] == "ok"


def test_predict_returns_minutes(client):
    reply = client.post("/predict", json=GOOD)
    assert reply.status_code == 200
    assert reply.json()["delivery_min"] > 0


@pytest.mark.parametrize("field, value", [("tiffins", 151), ("wait_at_station_min", -0.5)])
def test_client_rules_give_422(client, field, value):
    assert client.post("/predict", json={**GOOD, field: value}).status_code == 422


def test_edge_values_are_allowed(client):
    edge = {**GOOD, "tiffins": 150, "wait_at_station_min": 0}
    assert client.post("/predict", json=edge).status_code == 200


def test_prediction_writes_one_json_log_line(client):
    handler = log.handlers[0]
    buffer = io.StringIO()
    old_stream = handler.setStream(buffer)
    try:
        client.post("/predict", json=GOOD)
    finally:
        handler.setStream(old_stream)
    lines = buffer.getvalue().strip().splitlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert entry["message"] == "prediction"
    assert entry["route_zone"] == "Central"
    assert entry["delivery_min"] > 0
    assert "latency_ms" in entry


def test_missing_or_extra_field_gives_422(client):
    missing = {k: v for k, v in GOOD.items() if k != "route_zone"}
    assert client.post("/predict", json=missing).status_code == 422
    assert client.post("/predict", json={**GOOD, "delivery_min": 50}).status_code == 422
