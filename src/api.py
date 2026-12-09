"""FastAPI inference service for the trained churn model."""
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = Path("models/churn_model.joblib")

app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predicts customer churn probability from Telco customer attributes.",
    version="1.0.0",
)
_bundle = None


class CustomerInput(BaseModel):
    gender: str | None = None
    SeniorCitizen: int | None = Field(default=None, ge=0, le=1)
    Partner: str | None = None
    Dependents: str | None = None
    tenure: float | None = Field(default=None, ge=0)
    PhoneService: str | None = None
    MultipleLines: str | None = None
    InternetService: str | None = None
    OnlineSecurity: str | None = None
    OnlineBackup: str | None = None
    DeviceProtection: str | None = None
    TechSupport: str | None = None
    StreamingTV: str | None = None
    StreamingMovies: str | None = None
    Contract: str | None = None
    PaperlessBilling: str | None = None
    PaymentMethod: str | None = None
    MonthlyCharges: float | None = Field(default=None, ge=0)
    TotalCharges: float | None = Field(default=None, ge=0)


@app.on_event("startup")
def load_model():
    global _bundle
    if MODEL_PATH.exists():
        _bundle = joblib.load(MODEL_PATH)


@app.get("/")
def root():
    return {"message": "Customer Churn Prediction API", "docs": "/docs"}


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _bundle is not None}


@app.post("/predict")
def predict(customer: CustomerInput):
    if _bundle is None:
        raise HTTPException(
            status_code=503,
            detail="Model not found. Train it first: python -m src.train",
        )
    row = pd.DataFrame([customer.model_dump()])
    probability = float(_bundle["model"].predict_proba(row)[0, 1])
    threshold = float(_bundle["threshold"])
    prediction = int(probability >= threshold)
    risk = "high" if probability >= 0.65 else "medium" if probability >= 0.35 else "low"
    return {
        "churn_probability": round(probability, 4),
        "churn_prediction": prediction,
        "risk_level": risk,
        "decision_threshold": round(threshold, 4),
        "model": _bundle.get("model_name", "unknown"),
    }
