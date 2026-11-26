"""
API tests using FastAPI's TestClient and a separate in-memory database.
Run from the project folder:  pytest -v
"""

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database import Base, get_db
from app.main import app

# In-memory DB so tests never touch the real expenses.db
engine = create_engine(
    "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
)
TestingSession = sessionmaker(bind=engine)
Base.metadata.create_all(bind=engine)


def override_get_db():
    db = TestingSession()
    try:
        yield db
    finally:
        db.close()


app.dependency_overrides[get_db] = override_get_db
client = TestClient(app)

SAMPLE = {"title": "Pizza", "amount": 450, "category": "food", "spent_on": "2026-11-10"}


def test_create_and_get():
    r = client.post("/expenses", json=SAMPLE)
    assert r.status_code == 201
    exp_id = r.json()["id"]
    r = client.get(f"/expenses/{exp_id}")
    assert r.status_code == 200
    assert r.json()["title"] == "Pizza"


def test_validation_error():
    bad = {**SAMPLE, "amount": -5}
    assert client.post("/expenses", json=bad).status_code == 422


def test_update_and_delete():
    exp_id = client.post("/expenses", json=SAMPLE).json()["id"]
    r = client.put(f"/expenses/{exp_id}", json={"amount": 500})
    assert r.json()["amount"] == 500
    assert client.delete(f"/expenses/{exp_id}").status_code == 204
    assert client.get(f"/expenses/{exp_id}").status_code == 404


def test_filter_and_summary():
    client.post("/expenses", json={**SAMPLE, "category": "travel", "amount": 1000})
    travel = client.get("/expenses", params={"category": "travel"}).json()
    assert all(e["category"] == "travel" for e in travel)

    summary = client.get("/summary/2026/11").json()
    assert summary["total"] > 0
    assert "travel" in summary["by_category"]
