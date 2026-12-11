"""Train the customer churn model.

Pipeline: preprocessing -> SelectKBest feature selection -> Gradient Boosting,
tuned with RandomizedSearchCV. Saves the fitted pipeline to model/churn_model.joblib.

Run:  python train.py
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score)
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
DATA_PATH = os.path.join("data", "Telco-Customer-Churn.csv")
MODEL_DIR = "model"

# Threshold below 0.5 -> flag more customers as "will churn" (fewer false negatives).
# Missing a churner costs more than a wasted retention offer.
THRESHOLD = 0.35

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]


def load_data():
    df = pd.read_csv(DATA_PATH)
    df = df.drop(columns=["customerID"])
    # TotalCharges has blank strings for brand-new customers (tenure = 0)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0)
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    y = (df["Churn"] == "Yes").astype(int)
    X = df.drop(columns=["Churn"])
    return X, y


def build_pipeline():
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return Pipeline([
        ("prep", pre),
        ("select", SelectKBest(score_func=f_classif)),
        ("model", GradientBoostingClassifier(random_state=RANDOM_STATE)),
    ])


def main():
    X, y = load_data()
    print(f"Records: {len(X)} | churn rate: {y.mean():.1%}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

    param_dist = {
        "select__k": [10, 15, 20, 25, 30],
        "model__n_estimators": [100, 200, 300],
        "model__learning_rate": [0.03, 0.05, 0.1],
        "model__max_depth": [2, 3, 4],
        "model__subsample": [0.7, 0.85, 1.0],
        "model__min_samples_leaf": [1, 5, 10],
    }
    search = RandomizedSearchCV(
        build_pipeline(), param_dist, n_iter=20, scoring="roc_auc",
        cv=5, random_state=RANDOM_STATE, n_jobs=-1, verbose=1)
    search.fit(X_train, y_train)
    best = search.best_estimator_
    print("Best params:", search.best_params_)
    print(f"Best CV ROC-AUC: {search.best_score_:.4f}")

    proba = best.predict_proba(X_test)[:, 1]
    results = {"roc_auc": float(roc_auc_score(y_test, proba))}
    for name, thr in [("default_0.50", 0.5), (f"tuned_{THRESHOLD:.2f}", THRESHOLD)]:
        pred = (proba >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
        print(f"\n--- Threshold {thr} ---")
        print(classification_report(y_test, pred, target_names=["Stay", "Churn"]))
        print(f"False negatives (missed churners): {fn} | false positives: {fp}")
        results[name] = {"false_negatives": int(fn), "false_positives": int(fp),
                         "recall_churn": float(tp / (tp + fn))}
    print("Test ROC-AUC:", round(results["roc_auc"], 4))

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump({"pipeline": best, "threshold": THRESHOLD},
                os.path.join(MODEL_DIR, "churn_model.joblib"))
    with open(os.path.join(MODEL_DIR, "metrics.json"), "w") as f:
        json.dump({"best_params": {k: (v.item() if isinstance(v, np.generic) else v)
                                   for k, v in search.best_params_.items()},
                   "test": results}, f, indent=2)
    print("\nSaved model/churn_model.joblib")


if __name__ == "__main__":
    main()
