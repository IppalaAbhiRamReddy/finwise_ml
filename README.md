# FinWise ML Alerts Microservice 🚨🤖

A production-ready **Machine Learning microservice** that analyzes user financial transactions and generates intelligent spending alerts for the **FinWise** personal finance platform.

This service consumes **pre-trained ML models** and exposes them via a **FastAPI REST API**, following real-world microservice and MLOps best practices.

---

## 📌 Key Highlights

- ✅ Models trained **externally** (Jupyter / offline)
- ✅ Stateless **ML microservice** (FastAPI)
- ✅ Safe model loading (fail-fast)
- ✅ Health check endpoint
- ✅ Input validation & fault tolerance
- ✅ Designed as an **optional dependency** for FinWise
- ✅ Production-deployable (Render / Railway / Docker)

---

## 🧠 Architecture Overview

Jupyter / Offline Training
↓
Saved .pkl Models
↓
ML Alerts Microservice (FastAPI)
↓
Public API (Render / Railway)
↓
FinWise Backend (ML Adapter)
↓
Alerts UI (Frontend)


> ⚠️ The FinWise core application **never depends** on this service being available.

---

## 📁 Project Structure

finwise_ml/
├── app/
│ ├── init.py
│ ├── main.py # FastAPI entry point
│ ├── schemas.py # Request / response schemas
│ ├── ml_logic.py # Core ML inference logic
│ └── models/ # Pre-trained ML artifacts
│ ├── budget_breach_model.pkl
│ ├── category_risk_model.pkl
│ ├── spending_spike_model.pkl
│ └── spending_spike_scaler.pkl
├── tests/
│ └── test_health.py
├── requirements.txt
├── render.yaml # Deployment config (Render)
├── .gitignore
└── README.md

