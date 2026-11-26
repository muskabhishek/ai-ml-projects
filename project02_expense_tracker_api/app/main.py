"""
Project 2: Expense Tracker REST API

Run:   uvicorn app.main:app --reload
Docs:  http://127.0.0.1:8000/docs   (interactive Swagger UI)

REST endpoints
--------------
GET    /expenses                 list expenses (filter by category, date range; pagination)
GET    /expenses/{id}            get one expense
POST   /expenses                 create expense             -> 201 Created
PUT    /expenses/{id}            update expense (partial)
DELETE /expenses/{id}            delete expense             -> 204 No Content
GET    /summary/{year}/{month}   monthly total + breakdown by category
"""

from datetime import date

from fastapi import Depends, FastAPI, HTTPException, Query, status
from sqlalchemy import extract, func, select
from sqlalchemy.orm import Session

from . import models, schemas
from .database import Base, engine, get_db

Base.metadata.create_all(bind=engine)  # create the table on first run

app = FastAPI(
    title="Expense Tracker API",
    description="A simple REST API to track personal expenses.",
    version="1.0.0",
)


def get_expense_or_404(expense_id: int, db: Session) -> models.Expense:
    expense = db.get(models.Expense, expense_id)
    if expense is None:
        raise HTTPException(status_code=404, detail=f"Expense {expense_id} not found")
    return expense


@app.get("/", tags=["health"])
def root():
    return {"message": "Expense Tracker API is running. Visit /docs"}


@app.get("/expenses", response_model=list[schemas.ExpenseOut], tags=["expenses"])
def list_expenses(
    category: schemas.Category | None = None,
    start_date: date | None = None,
    end_date: date | None = None,
    skip: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=100),
    db: Session = Depends(get_db),
):
    query = select(models.Expense)
    if category:
        query = query.where(models.Expense.category == category.value)
    if start_date:
        query = query.where(models.Expense.spent_on >= start_date)
    if end_date:
        query = query.where(models.Expense.spent_on <= end_date)
    query = query.order_by(models.Expense.spent_on.desc()).offset(skip).limit(limit)
    return db.scalars(query).all()


@app.get("/expenses/{expense_id}", response_model=schemas.ExpenseOut, tags=["expenses"])
def get_expense(expense_id: int, db: Session = Depends(get_db)):
    return get_expense_or_404(expense_id, db)


@app.post(
    "/expenses",
    response_model=schemas.ExpenseOut,
    status_code=status.HTTP_201_CREATED,
    tags=["expenses"],
)
def create_expense(payload: schemas.ExpenseCreate, db: Session = Depends(get_db)):
    data = payload.model_dump()
    data["category"] = payload.category.value
    expense = models.Expense(**data)
    db.add(expense)
    db.commit()
    db.refresh(expense)
    return expense


@app.put("/expenses/{expense_id}", response_model=schemas.ExpenseOut, tags=["expenses"])
def update_expense(
    expense_id: int, payload: schemas.ExpenseUpdate, db: Session = Depends(get_db)
):
    expense = get_expense_or_404(expense_id, db)
    for field, value in payload.model_dump(exclude_unset=True).items():
        if field == "category" and value is not None:
            value = value.value
        setattr(expense, field, value)
    db.commit()
    db.refresh(expense)
    return expense


@app.delete(
    "/expenses/{expense_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["expenses"]
)
def delete_expense(expense_id: int, db: Session = Depends(get_db)):
    expense = get_expense_or_404(expense_id, db)
    db.delete(expense)
    db.commit()


@app.get("/summary/{year}/{month}", response_model=schemas.MonthlySummary, tags=["reports"])
def monthly_summary(year: int, month: int, db: Session = Depends(get_db)):
    if not 1 <= month <= 12:
        raise HTTPException(status_code=422, detail="month must be between 1 and 12")

    rows = db.execute(
        select(models.Expense.category, func.sum(models.Expense.amount), func.count())
        .where(extract("year", models.Expense.spent_on) == year)
        .where(extract("month", models.Expense.spent_on) == month)
        .group_by(models.Expense.category)
    ).all()

    by_category = {cat: round(total, 2) for cat, total, _ in rows}
    return schemas.MonthlySummary(
        year=year,
        month=month,
        total=round(sum(by_category.values()), 2),
        count=sum(cnt for _, _, cnt in rows),
        by_category=by_category,
    )
