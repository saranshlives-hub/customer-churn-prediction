"""Flask web app that serves churn predictions.

Run:  python app.py   ->  http://127.0.0.1:5000
"""
import os

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

from train import CATEGORICAL, NUMERIC

app = Flask(__name__)

MODEL_PATH = os.path.join("model", "churn_model.joblib")
if not os.path.exists(MODEL_PATH):
    raise SystemExit(f"Model file not found at '{MODEL_PATH}'. Run `python train.py` first.")
try:
    bundle = joblib.load(MODEL_PATH)
except Exception as e:  # e.g. model trained with a different scikit-learn version
    raise SystemExit(f"Could not load '{MODEL_PATH}' ({type(e).__name__}). "
                     "Rebuild it for your environment with `python train.py`.")
pipeline, THRESHOLD = bundle["pipeline"], bundle["threshold"]

# Dropdown options shown on the form
OPTIONS = {
    "gender": ["Female", "Male"],
    "SeniorCitizen": ["No", "Yes"],
    "Partner": ["Yes", "No"],
    "Dependents": ["No", "Yes"],
    "PhoneService": ["Yes", "No"],
    "MultipleLines": ["No", "Yes", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["No", "Yes", "No internet service"],
    "OnlineBackup": ["No", "Yes", "No internet service"],
    "DeviceProtection": ["No", "Yes", "No internet service"],
    "TechSupport": ["No", "Yes", "No internet service"],
    "StreamingTV": ["No", "Yes", "No internet service"],
    "StreamingMovies": ["No", "Yes", "No internet service"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["Yes", "No"],
    "PaymentMethod": ["Electronic check", "Mailed check",
                      "Bank transfer (automatic)", "Credit card (automatic)"],
}


# Allowed ranges for numeric inputs
RANGES = {"tenure": (0, 100), "MonthlyCharges": (0, 500), "TotalCharges": (0, 20000)}


def predict(form):
    row = {}
    for c in CATEGORICAL:
        if form[c] not in OPTIONS[c]:
            raise ValueError(f"{c} must be one of {OPTIONS[c]}")
        row[c] = form[c]
    for c in NUMERIC:
        value = float(form[c])
        low, high = RANGES[c]
        if not low <= value <= high:
            raise ValueError(f"{c} must be between {low} and {high}")
        row[c] = value
    prob = float(pipeline.predict_proba(pd.DataFrame([row]))[0, 1])
    return {"churn_probability": round(prob * 100, 1),
            "will_churn": prob >= THRESHOLD}


@app.route("/")
def index():
    return render_template("index.html", options=OPTIONS)


@app.route("/predict", methods=["POST"])
def predict_route():
    try:
        return jsonify(predict(request.form))
    except (KeyError, ValueError) as e:
        return jsonify({"error": f"Invalid input: {e}"}), 400


if __name__ == "__main__":
    # Debug mode only when FLASK_DEBUG=1 (never in production)
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1")
