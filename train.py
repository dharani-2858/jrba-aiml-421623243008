"""Task 2 - build, compare and check the churn model."""
# AI-assisted (Claude), drafted from the task brief - review every line and test it before you submit.

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

import prep

NUMERIC = ["tenure_months", "monthly_fee", "avg_speed_mbps",
           "outages_last_3m", "support_calls_last_3m", "late_payments_last_6m"]
CATEGORICAL = ["plan", "payment_mode"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "churned"
DEFAULT_PATH = "data/customers.csv"


def split_data(df, features=FEATURES):
    """Stratified 75/25 split with random_state=42."""
    return train_test_split(df[features], df[TARGET], test_size=0.25,
                            stratify=df[TARGET], random_state=42)


def build_pipeline(model, numeric=NUMERIC, categorical=CATEGORICAL):
    """Imputer + scaler for numbers, one-hot for text, then the model - all in ONE pipeline,
    so .fit(X_train, y_train) learns everything from the training rows only."""
    numbers = Pipeline([("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler())])
    columns = ColumnTransformer([("num", numbers, numeric),
                                 ("cat", OneHotEncoder(handle_unknown="ignore"), categorical)])
    return Pipeline([("prep", columns), ("model", model)])


def evaluate(pipe, X_test, y_test):
    """accuracy, precision, recall, f1 (class 1, 3 decimals) and the confusion matrix."""
    pred = pipe.predict(X_test)
    return {
        "accuracy": round(accuracy_score(y_test, pred), 3),
        "precision": round(precision_score(y_test, pred, zero_division=0), 3),
        "recall": round(recall_score(y_test, pred, zero_division=0), 3),
        "f1": round(f1_score(y_test, pred, zero_division=0), 3),
        "confusion": confusion_matrix(y_test, pred, labels=[0, 1]).tolist(),
    }


def group_report(y_true, y_pred, groups):
    """One row per group (A-Z): customers, actual %, predicted %, recall."""
    data = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(y_pred),
                         "g": np.asarray(groups)})
    rows = {}
    for name in sorted(data["g"].unique()):
        part = data[data["g"] == name]
        churners = part[part["y"] == 1]
        recall = (churners["p"] == 1).mean() if len(churners) else 0.0
        rows[name] = {
            "customers": len(part),
            "actual_churn_pct": round(part["y"].mean() * 100, 1),
            "predicted_churn_pct": round(part["p"].mean() * 100, 1),
            "recall": round(float(recall), 3),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def _line(name, metrics):
    return (f"{name:<18} accuracy={metrics['accuracy']:.3f} precision={metrics['precision']:.3f} "
            f"recall={metrics['recall']:.3f} f1={metrics['f1']:.3f} confusion={metrics['confusion']}")


def main(argv=None):
    args = sys.argv[1:] if argv is None else list(argv)
    path = args[0] if args else DEFAULT_PATH
    df = prep.clean_customers(prep.load_raw(path))
    X_train, X_test, y_train, y_test = split_data(df)
    print(f"Train rows: {len(X_train)}  Test rows: {len(X_test)}  (churners in test: {int(y_test.sum())})")

    models = {
        "baseline": DummyClassifier(strategy="most_frequent"),
        "logistic": LogisticRegression(max_iter=1000),
        "logistic_balanced": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "tree": DecisionTreeClassifier(max_depth=4, random_state=42),
    }
    results, fitted = {}, {}
    for name, model in models.items():
        pipe = build_pipeline(model).fit(X_train, y_train)
        fitted[name] = pipe
        results[name] = evaluate(pipe, X_test, y_test)
        print(_line(name, results[name]))

    # 5-fold cross-validation F1 of logistic_balanced, on the training rows only
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(
        build_pipeline(LogisticRegression(max_iter=1000, class_weight="balanced")),
        X_train, y_train, cv=cv, scoring="f1")
    print(f"5-fold CV F1 (logistic_balanced, training rows): {scores.mean():.3f} +/- {scores.std():.3f}")

    # Leakage experiment: add final_bill_raised as a third categorical feature
    leak_features = FEATURES + ["final_bill_raised"]
    leak_categorical = CATEGORICAL + ["final_bill_raised"]
    Xl_train, Xl_test, yl_train, yl_test = split_data(df, leak_features)
    leak_pipe = build_pipeline(LogisticRegression(max_iter=1000),
                               categorical=leak_categorical).fit(Xl_train, yl_train)
    results["leakage"] = evaluate(leak_pipe, Xl_test, yl_test)
    print(_line("leakage (logistic)", results["leakage"]))

    # Fairness check: logistic_balanced on the test set, by area_type
    pred = fitted["logistic_balanced"].predict(X_test)
    groups = df.loc[X_test.index, "area_type"]
    print("Group report (logistic_balanced, by area_type):")
    print(group_report(y_test, pred, groups).to_string())

    out = Path("out")
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
