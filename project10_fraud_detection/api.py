"""
FastAPI service that serves the fraud model.

Run:   uvicorn api:app --reload        -> http://127.0.0.1:8000/docs
Docker: docker build -t fraud-api .  &&  docker run -p 8000:8000 fraud-api

Endpoints
  GET  /health          liveness check
  GET  /model-info      model name, metrics, threshold
  POST /predict         score one transaction
  POST /predict/batch   score up to 1000 transactions
"""

import json
from contextlib import asynccontextmanager
from enum import Enum
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_DIR = Path(__file__).parent / "models"
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once at startup instead of on every request."""
    state["model"] = joblib.load(MODEL_DIR / "fraud_model.joblib")
    state["info"] = json.loads((MODEL_DIR / "model_info.json").read_text())
    yield
    state.clear()


app = FastAPI(title="Fraud Detection API", version="1.0.0", lifespan=lifespan)


class Merchant(str, Enum):
    grocery = "grocery"
    fuel = "fuel"
    restaurant = "restaurant"
    electronics = "electronics"
    travel = "travel"
    online_retail = "online_retail"
    jewelry = "jewelry"


class Transaction(BaseModel):
    amount: float = Field(..., gt=0, examples=[1250.0])
    hour: int = Field(..., ge=0, le=23, examples=[2])
    distance_from_home_km: float = Field(..., ge=0, examples=[180.5])
    distance_from_last_txn_km: float = Field(..., ge=0, examples=[75.0])
    ratio_to_median_purchase: float = Field(..., ge=0, examples=[6.2])
    repeat_retailer: bool = Field(..., examples=[False])
    used_chip: bool = Field(..., examples=[False])
    used_pin: bool = Field(..., examples=[False])
    online_order: bool = Field(..., examples=[True])
    merchant_category: Merchant = Field(..., examples=["electronics"])


class Prediction(BaseModel):
    fraud_probability: float
    is_fraud: bool
    risk_level: str
    action: str


def to_frame(txns: list[Transaction]) -> pd.DataFrame:
    rows = []
    for t in txns:
        row = t.model_dump()
        row["merchant_category"] = t.merchant_category.value
        for col in ["repeat_retailer", "used_chip", "used_pin", "online_order"]:
            row[col] = int(row[col])
        rows.append(row)
    return pd.DataFrame(rows)[state["info"]["features"]]


def decide(p: float) -> Prediction:
    threshold = state["info"]["threshold"]
    if p >= 0.9:
        risk, action = "HIGH", "BLOCK transaction and alert customer"
    elif p >= threshold:
        risk, action = "MEDIUM", "Hold and send OTP verification"
    elif p >= 0.2:
        risk, action = "LOW", "Approve and monitor"
    else:
        risk, action = "VERY LOW", "Approve"
    return Prediction(fraud_probability=round(p, 4), is_fraud=p >= threshold, risk_level=risk, action=action)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in state}


@app.get("/model-info")
def model_info():
    return state["info"]


@app.post("/predict", response_model=Prediction)
def predict(txn: Transaction):
    p = float(state["model"].predict_proba(to_frame([txn]))[0, 1])
    return decide(p)


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(txns: list[Transaction]):
    if not 1 <= len(txns) <= 1000:
        raise HTTPException(status_code=422, detail="Send between 1 and 1000 transactions")
    probs = state["model"].predict_proba(to_frame(txns))[:, 1]
    return [decide(float(p)) for p in probs]
