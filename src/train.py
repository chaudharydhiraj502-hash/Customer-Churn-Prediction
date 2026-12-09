"""Train, tune, evaluate, and export the customer churn model."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer

from src.features import (
    BASE_FEATURES, CATEGORICAL_COLUMNS, ENGINEERED_CATEGORICAL,
    ENGINEERED_NUMERIC, NUMERIC_COLUMNS, engineer_features,
)


def load_dataset(path: str) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(path)
    if "Churn" not in df.columns:
        raise ValueError("Dataset must contain a 'Churn' target column.")
    df = df.drop_duplicates().copy()
    y = df["Churn"].astype(str).str.strip().str.lower().map(
        {"yes": 1, "no": 0, "1": 1, "0": 0}
    )
    valid = y.notna()
    df, y = df.loc[valid].copy(), y.loc[valid].astype(int)
    # CustomerID is an identifier, not a predictive feature.
    df = df.drop(columns=["Churn", "customerID", "CustomerID"], errors="ignore")
    if "TotalCharges" in df:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    return df, y


def build_preprocessor() -> Pipeline:
    numeric = NUMERIC_COLUMNS + ENGINEERED_NUMERIC
    categorical = CATEGORICAL_COLUMNS + ENGINEERED_CATEGORICAL
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    columns = ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("categorical", categorical_pipe, categorical),
    ])
    return Pipeline([
        ("features", FunctionTransformer(engineer_features, validate=False)),
        ("preprocess", columns),
    ])


def build_searches(quick: bool = False):
    cv = StratifiedKFold(n_splits=3 if quick else 5, shuffle=True, random_state=42)
    base = build_preprocessor()
    models = {
        "logistic_regression": (
            LogisticRegression(max_iter=1500, class_weight="balanced", solver="liblinear"),
            {"classifier__C": [0.1, 1.0] if quick else [0.01, 0.1, 1.0, 10.0]},
        ),
        "random_forest": (
            RandomForestClassifier(random_state=42, class_weight="balanced", n_jobs=-1),
            {
                "classifier__n_estimators": [150] if quick else [150, 300],
                "classifier__max_depth": [None, 12],
                "classifier__min_samples_leaf": [2, 4],
            },
        ),
        "hist_gradient_boosting": (
            HistGradientBoostingClassifier(random_state=42),
            {
                "classifier__learning_rate": [0.1] if quick else [0.05, 0.1],
                "classifier__max_iter": [100] if quick else [100, 200],
                "classifier__max_leaf_nodes": [15, 31],
            },
        ),
    }
    searches = {}
    for name, (estimator, grid) in models.items():
        pipe = Pipeline([("features", base), ("classifier", estimator)])
        searches[name] = GridSearchCV(
            pipe, grid, scoring="roc_auc", cv=cv, n_jobs=-1,
            refit=True, error_score="raise",
        )
    return searches, cv


def choose_f2_threshold(y_true, probabilities):
    thresholds = np.linspace(0.10, 0.90, 81)
    scores = [_f2(y_true, probabilities >= t) for t in thresholds]
    return float(thresholds[int(np.argmax(scores))])


def _f2(y_true, pred):
    p = precision_score(y_true, pred, zero_division=0)
    r = recall_score(y_true, pred, zero_division=0)
    return 5 * p * r / (4 * p + r) if (4 * p + r) else 0.0


def train(data_path: str, output_dir: str, quick: bool = False):
    X, y = load_dataset(data_path)
    if y.nunique() != 2 or y.value_counts().min() < 5:
        raise ValueError("Need at least 5 examples in each of the two churn classes.")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    searches, cv = build_searches(quick)
    leaderboard = []
    best_name, best_search, best_auc = None, None, -np.inf
    for name, search in searches.items():
        print(f"\nTuning {name} ...")
        search.fit(X_train, y_train)
        leaderboard.append({
            "model": name,
            "cv_roc_auc": float(search.best_score_),
            "best_params": search.best_params_,
        })
        print(f"{name}: CV ROC-AUC={search.best_score_:.4f}")
        if search.best_score_ > best_auc:
            best_name, best_search, best_auc = name, search, search.best_score_

    # Obtain out-of-fold probabilities from the selected model on training data
    # to set a threshold without using the held-out test set.
    oof_prob = cross_val_predict(
        best_search.best_estimator_, X_train, y_train,
        cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]
    threshold = choose_f2_threshold(y_train, oof_prob)

    best_model = best_search.best_estimator_
    probabilities = best_model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)
    metrics = {
        "selected_model": best_name,
        "selection_metric": "mean cross-validation ROC-AUC",
        "best_cv_roc_auc": float(best_auc),
        "decision_threshold": threshold,
        "test_roc_auc": float(roc_auc_score(y_test, probabilities)),
        "test_average_precision_pr_auc": float(average_precision_score(y_test, probabilities)),
        "test_precision": float(precision_score(y_test, predictions, zero_division=0)),
        "test_recall": float(recall_score(y_test, predictions, zero_division=0)),
        "test_f1": float(f1_score(y_test, predictions, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "classification_report": classification_report(
            y_test, predictions, output_dict=True, zero_division=0
        ),
        "leaderboard": leaderboard,
        "business_note": "Threshold optimized for F2 on training out-of-fold predictions to emphasize churn recall; choose a production threshold using retention economics and campaign capacity.",
    }
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"model": best_model, "threshold": threshold, "model_name": best_name},
        out / "churn_model.joblib",
    )
    with open(out / "evaluation.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print("\nSelected:", best_name)
    print(json.dumps({k: v for k, v in metrics.items() if k != "classification_report"}, indent=2))
    print(f"\nSaved model to {out / 'churn_model.joblib'}")
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/Telco-Customer-Churn.csv")
    parser.add_argument("--output", default="models")
    parser.add_argument("--quick", action="store_true", help="Smaller grids/fewer folds for a smoke test")
    args = parser.parse_args()
    train(args.data, args.output, args.quick)


if __name__ == "__main__":
    main()
