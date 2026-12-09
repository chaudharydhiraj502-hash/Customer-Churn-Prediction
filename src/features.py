"""Feature engineering utilities for the IBM Telco churn schema."""
import numpy as np
import pandas as pd

NUMERIC_COLUMNS = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_COLUMNS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]
BASE_FEATURES = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS
ENGINEERED_NUMERIC = ["avg_monthly_spend", "services_count"]
ENGINEERED_CATEGORICAL = ["tenure_group"]


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with robustly engineered features.

    Missing input columns are created as NaN so inference can tolerate omitted
    optional fields; the downstream imputers handle them.
    """
    df = frame.copy()
    for col in BASE_FEATURES:
        if col not in df.columns:
            df[col] = np.nan

    for col in ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    tenure = df["tenure"].fillna(0).clip(lower=0)
    total = df["TotalCharges"]
    monthly = df["MonthlyCharges"]
    df["avg_monthly_spend"] = total.div(tenure.replace(0, np.nan))
    df["avg_monthly_spend"] = df["avg_monthly_spend"].replace(
        [np.inf, -np.inf], np.nan
    )
    df["avg_monthly_spend"] = df["avg_monthly_spend"].fillna(monthly)

    service_cols = [
        "PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
        "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    ]
    def is_active(value):
        return str(value).strip().lower() == "yes"
    df["services_count"] = df[service_cols].apply(
        lambda col: col.map(is_active)
    ).sum(axis=1).astype(float)

    df["tenure_group"] = pd.cut(
        tenure,
        bins=[-1, 12, 24, 48, 72, np.inf],
        labels=["0-12", "13-24", "25-48", "49-72", "72+"],
        include_lowest=True,
    ).astype("object")
    return df[BASE_FEATURES + ENGINEERED_NUMERIC + ENGINEERED_CATEGORICAL]
