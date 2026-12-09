# Customer Churn Prediction Pipeline

An end-to-end supervised machine-learning project for predicting customer churn in a subscription/telecom business. It uses **Python, pandas, scikit-learn, imbalanced-learn-free preprocessing, joblib, and FastAPI**.

## What is included

- Data loading and cleaning, including missing-value handling and categorical one-hot encoding.
- Three engineered features: `tenure_group`, `avg_monthly_spend`, and `services_count`.
- Numerical scaling with `StandardScaler`.
- Three classifiers: Logistic Regression, Random Forest, and HistGradientBoosting.
- Hyperparameter tuning with stratified cross-validation (`GridSearchCV`).
- Evaluation using ROC-AUC, precision, recall, F1, average precision (PR-AUC), and a confusion matrix.
- A business-oriented threshold selected by maximizing F2 on validation predictions (recall is weighted more heavily than precision).
- FastAPI endpoints for health checks and churn predictions.
- A synthetic-data generator for a quick offline smoke test. For a realistic assignment run, use the public IBM Telco Customer Churn CSV described below.

## Project structure

```text
customer-churn-prediction-pipeline/
├── data/                  # Place the CSV here (not committed)
├── models/                # Trained model bundle is saved here
├── scripts/
│   ├── download_data.py   # Downloads the IBM Telco sample dataset
│   └── make_demo_data.py  # Generates offline demo data
├── src/
│   ├── __init__.py
│   ├── features.py        # Feature engineering
│   ├── train.py           # Training, tuning, evaluation, model export
│   └── api.py             # FastAPI application
├── tests/
│   └── test_features.py
├── requirements.txt
└── README.md
```

## 1. Setup

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

## 2. Get the dataset

The project is configured for the **IBM Telco Customer Churn** dataset (commonly used for churn prediction demonstrations).

Try the downloader:

```bash
python scripts/download_data.py
```

If the download URL is unavailable, download the IBM Telco Customer Churn CSV from the IBM sample-data repository or another trusted copy and save it as:

`data/Telco-Customer-Churn.csv`

The target column should be `Churn` (`Yes`/`No`). The expected source columns are the standard IBM Telco fields, including `tenure`, `MonthlyCharges`, and `TotalCharges`.

For an offline functionality test only, generate demo data:

```bash
python scripts/make_demo_data.py
```

**Important:** the generated demo data is synthetic and must not be described as real customer data. Use the IBM Telco CSV for the final assignment analysis.

## 3. Train and evaluate

```bash
python -m src.train --data data/Telco-Customer-Churn.csv --output models
```

The script:
1. removes duplicate rows and identifier columns;
2. coerces `TotalCharges` to numeric and treats invalid/blank values as missing;
3. imputes missing numerical and categorical values inside the pipeline;
4. engineers three features;
5. tunes all three models with stratified 5-fold cross-validation using ROC-AUC;
6. evaluates the best cross-validation model on a held-out test set;
7. chooses an F2-oriented probability threshold using out-of-fold training predictions;
8. saves `models/churn_model.joblib` and `models/evaluation.json`.

The first run may take a few minutes because of cross-validation. For a faster smoke test:

```bash
python -m src.train --data data/demo_churn.csv --output models --quick
```

## 4. Run the REST API

After training:

```bash
uvicorn src.api:app --reload
```

Open interactive API documentation at `http://127.0.0.1:8000/docs`.

### Example request

`POST /predict`

```json
{
  "gender": "Female",
  "SeniorCitizen": 0,
  "Partner": "Yes",
  "Dependents": "No",
  "tenure": 3,
  "PhoneService": "Yes",
  "MultipleLines": "No",
  "InternetService": "Fiber optic",
  "OnlineSecurity": "No",
  "OnlineBackup": "No",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "No",
  "StreamingMovies": "No",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 85.5,
  "TotalCharges": 256.5
}
```

Example response:

```json
{
  "churn_probability": 0.73,
  "churn_prediction": 1,
  "risk_level": "high",
  "decision_threshold": 0.38
}
```

`churn_prediction` is `1` for likely churn and `0` otherwise. The threshold is learned from training out-of-fold predictions; it is not assumed to be 0.50.

Other endpoints:
- `GET /health` — service and model status.
- `GET /` — basic API information.

## 5. Business interpretation

A false negative means a customer who will churn is not flagged. This can mean lost recurring revenue. A false positive means the business may spend retention resources on a customer who would have stayed. The selected F2 threshold emphasizes recall to catch more at-risk customers, while the evaluation report also shows precision and PR-AUC so the trade-off is visible.

A production team should set the final threshold using actual retention-offer costs, customer lifetime value, campaign capacity, and measured intervention success. This project uses F2 as a transparent educational proxy, not a complete financial optimization.

## 6. Tests

```bash
pytest -q
```

## Notes and limitations

- The public Telco dataset is a teaching dataset, not a live production feed.
- Model scores depend on the exact CSV version, train/test split, and library versions.
- The API expects the standard Telco input fields. Missing values are accepted and imputed by the pipeline.
- Do not send personally identifiable customer information to a public demo deployment.
