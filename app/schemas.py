"""
Request & response schemas for ML alerts service.
"""

from typing import List
from pydantic import BaseModel


class Transaction(BaseModel):
    date: str
    category: str
    amount: float
    type: str
    budget_limit: float


class MLRequest(BaseModel):
    user_id: int
    transactions: List[Transaction]


class MLInsight(BaseModel):
    type: str
    message: str
    confidence: float


class MLResponse(BaseModel):
    status: str
    insights: List[MLInsight]
