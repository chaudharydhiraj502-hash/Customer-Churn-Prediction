import pandas as pd
from src.features import engineer_features


def test_engineered_features_exist_and_are_valid():
    frame = pd.DataFrame({
        "tenure": [3, 30],
        "MonthlyCharges": [50.0, 80.0],
        "TotalCharges": [150.0, 2400.0],
        "PhoneService": ["Yes", "No"],
        "MultipleLines": ["No", "No"],
        "OnlineSecurity": ["No", "Yes"],
        "OnlineBackup": ["No", "No"],
        "DeviceProtection": ["No", "Yes"],
        "TechSupport": ["No", "No"],
        "StreamingTV": ["No", "Yes"],
        "StreamingMovies": ["No", "Yes"],
    })
    result = engineer_features(frame)
    assert {"tenure_group", "avg_monthly_spend", "services_count"}.issubset(result.columns)
    assert result.loc[0, "avg_monthly_spend"] == 50.0
    assert result.loc[0, "services_count"] == 1
