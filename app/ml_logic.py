"""
Core ML logic.
Loads trained models and generates alerts.
"""

import joblib
import pandas as pd
import numpy as np

try:
    spike_model = joblib.load("app/models/spending_spike_model.pkl")
    spike_scaler = joblib.load("app/models/spending_spike_scaler.pkl")
    category_model = joblib.load("app/models/category_risk_model.pkl")
    budget_model = joblib.load("app/models/budget_breach_model.pkl")
except Exception as e:
    raise RuntimeError(f"Model loading failed: {e}")


def generate_ml_alerts(transactions):
    alerts = []

    df = pd.DataFrame([t.dict() for t in transactions])
    df["date"] = pd.to_datetime(df["date"])

    # ---------- 1️⃣ Spending Spike ----------
    monthly_total = df[df["type"] == "expense"]["amount"].sum()
    scaled = spike_scaler.transform([[monthly_total]])

    if spike_model.predict(scaled)[0] == -1:
        raw_score = abs(spike_model.decision_function(scaled)[0])
        confidence = min(0.95, raw_score / 5)

        alerts.append({
            "type": "spending_spike",
            "message": "Your spending this month is unusually high compared to your past behavior.",
            "confidence": round(confidence, 2)
        })

    # ---------- 2️⃣ Category Risk ----------
    category_spend = (
        df.groupby("category")["amount"].sum().reset_index()
    )

    if not category_spend.empty:
        # Percentage change between categories (simple trend signal)
        ratios = category_spend["amount"].pct_change().fillna(0)

        predictions = category_model.predict(
            ratios.values.reshape(-1, 1)
        )

        if predictions.any():
            # Heuristic confidence: larger growth → higher confidence
            confidence = min(
                0.9,                       # upper cap (never claim certainty)
                max(ratios) if len(ratios) else 0.6
            )

            alerts.append({
                "type": "category_risk",
                "message": "Some spending categories show risky upward trends.",
                "confidence": round(confidence, 2)
            })


    # ---------- 3️⃣ Budget Breach ----------
    df["spent_ratio"] = df["amount"] / df["budget_limit"]
    total_ratio = df["spent_ratio"].sum()

    prediction = budget_model.predict([[total_ratio]])[0]

    if prediction == 1:
        # Heuristic confidence: closer to (or beyond) 1.0 → higher confidence
        confidence = min(
            0.95,          # strong but not absolute
            total_ratio    # spending pressure signal
        )

        alerts.append({
            "type": "budget_breach",
            "message": "You are likely to exceed your budget this month.",
            "confidence": round(confidence, 2)
        })


    return alerts
