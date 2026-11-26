# Project 2: Expense Tracker REST API (FastAPI)

A backend REST API to record and analyze personal expenses. It supports full CRUD, filtering, pagination, input validation and monthly reports.

## Tech
FastAPI · Pydantic v2 · SQLAlchemy 2.0 · SQLite · Uvicorn · pytest

## Endpoints
| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/expenses?category=food&start_date=2026-11-01&limit=20` | List with filters + pagination |
| GET | `/expenses/{id}` | Get one (404 if missing) |
| POST | `/expenses` | Create (201) |
| PUT | `/expenses/{id}` | Partial update |
| DELETE | `/expenses/{id}` | Delete (204) |
| GET | `/summary/{year}/{month}` | Monthly total + category breakdown |

## Structure
```
app/
  database.py   # engine, session, get_db dependency
  models.py     # SQLAlchemy table
  schemas.py    # Pydantic request/response models + validation
  main.py       # routes
tests/test_api.py
```

## Run
```bash
uvicorn app.main:app --reload
# open http://127.0.0.1:8000/docs and try the endpoints
pytest -v
```
