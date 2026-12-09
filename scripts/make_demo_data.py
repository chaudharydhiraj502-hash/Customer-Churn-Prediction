"""Create synthetic data for offline smoke tests; not real customer data."""
from pathlib import Path
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 1200
tenure = rng.integers(0, 73, n)
monthly = rng.normal(68, 25, n).clip(18, 120)
contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[.55, .25, .20])
internet = rng.choice(["DSL", "Fiber optic", "No"], n, p=[.35, .48, .17])
p = 1 / (1 + np.exp(-(-1.7 + .035 * (monthly - 65) - .035 * tenure + .9 * (contract == "Month-to-month") + .45 * (internet == "Fiber optic"))))
churn = np.where(rng.random(n) < p, "Yes", "No")
yes_no = lambda prob=.5: rng.choice(["Yes", "No"], n, p=[prob, 1-prob])
df = pd.DataFrame({
    "customerID": [f"DEMO{i:05d}" for i in range(n)],
    "gender": rng.choice(["Female", "Male"], n),
    "SeniorCitizen": rng.integers(0, 2, n),
    "Partner": yes_no(.48), "Dependents": yes_no(.30),
    "tenure": tenure, "PhoneService": yes_no(.9), "MultipleLines": yes_no(.45),
    "InternetService": internet, "OnlineSecurity": yes_no(.35),
    "OnlineBackup": yes_no(.45), "DeviceProtection": yes_no(.42),
    "TechSupport": yes_no(.35), "StreamingTV": yes_no(.5),
    "StreamingMovies": yes_no(.5), "Contract": contract,
    "PaperlessBilling": yes_no(.6),
    "PaymentMethod": rng.choice(["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"], n),
    "MonthlyCharges": monthly,
    "TotalCharges": (monthly * tenure + rng.normal(0, 25, n)).clip(0),
    "Churn": churn,
})
# Deliberately insert a few missing values to exercise imputers.
for col in ["TotalCharges", "OnlineSecurity", "MonthlyCharges"]:
    df.loc[rng.choice(n, 12, replace=False), col] = np.nan
Path("data").mkdir(exist_ok=True)
df.to_csv("data/demo_churn.csv", index=False)
print("Created data/demo_churn.csv (synthetic demo data, not real customer data).")
