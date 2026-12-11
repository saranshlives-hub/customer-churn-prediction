# Customer Churn Prediction System

An end-to-end machine learning project that predicts whether a telecom customer is likely to leave (churn), served through a Flask web app for real-time predictions.

## Results (held-out 20% test set, 1,409 customers)

| Metric | Value |
|---|---|
| ROC-AUC | 0.84 |
| Churn recall @ default threshold (0.50) | 51% (182 churners missed) |
| Churn recall @ tuned threshold (0.35) | 72% (103 churners missed) |

Missing a customer who is about to leave costs more than sending a retention offer to someone who would have stayed, so the decision threshold was lowered to reduce false negatives, at the cost of more false positives.

## Tech Stack
Python, pandas, scikit-learn, XGBoost, SHAP, Flask, Tailwind CSS (CDN)

## How It Works
1. **Data**: IBM Telco Customer Churn dataset (7,043 customers, 26.5% churn).
2. **Preprocessing**: fix blank `TotalCharges`, scale numeric features, one-hot encode categoricals.
3. **Feature selection**: `SelectKBest` (ANOVA F-test).
4. **Model**: `GradientBoostingClassifier`, tuned with `RandomizedSearchCV` (20 candidates, 5-fold CV, ROC-AUC).
5. **Threshold tuning**: probability cut-off lowered to 0.35 to catch more churners.
6. **Serving**: the whole pipeline is saved with joblib and loaded by a Flask app.

## Analysis Notebooks
| Notebook | What it does |
|---|---|
| `notebooks/01_eda.ipynb` | Who churns and why: contract, tenure, services, payment method |
| `notebooks/02_model_comparison.ipynb` | Logistic Regression vs Random Forest vs Gradient Boosting vs XGBoost (all about 0.84 ROC-AUC), plus threshold trade-off |
| `notebooks/03_shap_explainability.ipynb` | SHAP explanations: global drivers and per-customer reasons |

## Project Structure
```
├── data/Telco-Customer-Churn.csv
├── notebooks/             # EDA, model comparison, SHAP
├── images/                # charts used in the notebooks
├── model/                 # saved model + metrics (created by train.py)
├── templates/index.html   # web form
├── train.py               # training + evaluation
├── app.py                 # Flask app
├── requirements.txt       # app dependencies
└── requirements-notebooks.txt
```

## Run Locally
```bash
pip install -r requirements.txt        # add requirements-notebooks.txt to run the notebooks
python train.py     # trains and saves model/churn_model.joblib
python app.py       # open http://127.0.0.1:5000
```

## Future Improvements
- Show SHAP reasons for each prediction inside the web app
- Handle class imbalance with SMOTE or class weights
- Deploy on Render
