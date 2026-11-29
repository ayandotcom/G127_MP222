"""Prediction service for the Dabba Relay Union: POST /predict and GET /health."""
import logging
import sys
import time
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field
from pythonjsonlogger.json import JsonFormatter

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "model.joblib"
MODEL_VERSION = "champion"


def make_logger():
    """One JSON line per event, to stdout only (never to a file)."""
    logger = logging.getLogger("mp222")
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonFormatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


log = make_logger()


class Batch(BaseModel):
    """Exactly the fields the client sends. The two client rules live here, so a bad
    request gets 422 before it ever reaches the model."""
    model_config = ConfigDict(extra="forbid")

    distance_km: float = Field(..., gt=0, description="route length in km")
    tiffins: int = Field(..., ge=1, le=150, description="rule 1: above 150 is impossible")
    handovers: int = Field(..., ge=0)
    wait_at_station_min: float = Field(..., ge=0, description="rule 2: below 0 is a typing mistake")
    rider_age: int = Field(..., ge=14, le=100)
    temp_c: float = Field(..., ge=-10, le=55)
    transport: Literal["bicycle", "local_train", "scooter"]
    route_zone: Literal["Central", "Suburb", "Old City"]


class Prediction(BaseModel):
    delivery_min: float
    model_version: str


app = FastAPI(title="MP222 tiffin delivery time", version="1.0")
app.state.model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": app.state.model is not None}


@app.post("/predict", response_model=Prediction)
def predict(batch: Batch):
    started = time.perf_counter()
    row = pd.DataFrame([batch.model_dump()])
    minutes = round(float(app.state.model.predict(row)[0]), 2)
    # Only route facts are logged: the request holds no personal details of a customer.
    log.info("prediction", extra={
        "route_zone": batch.route_zone, "transport": batch.transport,
        "tiffins": batch.tiffins, "delivery_min": minutes,
        "latency_ms": round((time.perf_counter() - started) * 1000, 2),
        "model_version": MODEL_VERSION,
    })
    return Prediction(delivery_min=minutes, model_version=MODEL_VERSION)
