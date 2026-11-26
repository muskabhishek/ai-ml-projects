"""Run with:  pytest -v   (train.py must have been run first)"""

from fastapi.testclient import TestClient

from api import app

SUSPICIOUS = {
    "amount": 2500, "hour": 3, "distance_from_home_km": 300, "distance_from_last_txn_km": 150,
    "ratio_to_median_purchase": 9.0, "repeat_retailer": False, "used_chip": False,
    "used_pin": False, "online_order": True, "merchant_category": "electronics",
}
NORMAL = {
    "amount": 45, "hour": 13, "distance_from_home_km": 3, "distance_from_last_txn_km": 1,
    "ratio_to_median_purchase": 0.9, "repeat_retailer": True, "used_chip": True,
    "used_pin": True, "online_order": False, "merchant_category": "grocery",
}


def test_health():
    with TestClient(app) as client:
        assert client.get("/health").json()["model_loaded"] is True


def test_fraud_vs_normal():
    with TestClient(app) as client:
        fraud = client.post("/predict", json=SUSPICIOUS).json()
        legit = client.post("/predict", json=NORMAL).json()
        assert fraud["is_fraud"] is True
        assert legit["is_fraud"] is False


def test_batch_and_validation():
    with TestClient(app) as client:
        r = client.post("/predict/batch", json=[SUSPICIOUS, NORMAL])
        assert r.status_code == 200 and len(r.json()) == 2
        assert client.post("/predict", json={**NORMAL, "hour": 25}).status_code == 422
