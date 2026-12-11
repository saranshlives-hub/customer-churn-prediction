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
bundle = joblib.load(MODEL_PATH)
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


def predict(form):
    row = {c: form[c] for c in CATEGORICAL}
    for c in NUMERIC:
        row[c] = float(form[c])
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
    app.run(debug=True)
