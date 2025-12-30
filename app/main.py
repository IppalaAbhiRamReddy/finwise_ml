"""
FastAPI entry point for ML Alerts Service.
"""

from fastapi import FastAPI
from app.schemas import MLRequest, MLResponse
from app.ml_logic import generate_ml_alerts

app = FastAPI(title="FinWise ML Alerts Service")


@app.post("/api/insights", response_model=MLResponse)
def get_ml_insights(payload: MLRequest):
    insights = generate_ml_alerts(payload.transactions)

    return {
        "status": "ok",
        "insights": insights
    }

@app.get("/health")
def health():
    """
    Health check endpoint for monitoring & uptime verification.
    """
    return {
        "status": "ok",
        "models_loaded": True
    }
