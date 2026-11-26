"""Pydantic schemas = what the API accepts and returns (request/response validation)."""

from datetime import date
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class Category(str, Enum):
    food = "food"
    travel = "travel"
    shopping = "shopping"
    bills = "bills"
    health = "health"
    education = "education"
    other = "other"


class ExpenseBase(BaseModel):
    title: str = Field(..., min_length=2, max_length=100, examples=["Lunch at cafe"])
    amount: float = Field(..., gt=0, examples=[250.0])
    category: Category = Field(..., examples=["food"])
    spent_on: date = Field(..., examples=["2026-11-20"])
    note: str | None = Field(None, max_length=255)


class ExpenseCreate(ExpenseBase):
    pass


class ExpenseUpdate(BaseModel):
    """All fields optional so the client can update only what changed."""

    title: str | None = Field(None, min_length=2, max_length=100)
    amount: float | None = Field(None, gt=0)
    category: Category | None = None
    spent_on: date | None = None
    note: str | None = Field(None, max_length=255)


class ExpenseOut(ExpenseBase):
    id: int
    model_config = ConfigDict(from_attributes=True)  # read data from ORM objects


class MonthlySummary(BaseModel):
    year: int
    month: int
    total: float
    count: int
    by_category: dict[str, float]
