# Customer Churn Prediction System

An end-to-end machine learning project that predicts whether a telecom customer is likely to leave (churn), served through a Flask web app for real-time predictions.

## Results (held-out 20% test set, 1,409 customers)

| Metric | Value |
|---|---|
| ROC-AUC | 0.84 |
| Churn recall @ default threshold (0.50) | 51% (182 churners missed, 104 false alarms) |
| Churn recall @ chosen threshold (0.22) | 83% (64 churners missed, 321 false alarms) |

**How the threshold was chosen:** I assumed a missed churner costs 3x as much as a wasted retention offer, then picked the threshold that minimises that cost using out-of-fold predictions on the *training* set only. The test set was used once, for the final report. The 3:1 ratio is a business assumption (`FN_COST_RATIO` in `train.py`); change it and re-run to see the trade-off move. Precision drops to about 49%, so roughly half of flagged customers would have stayed.

## Tech Stack
Python, pandas, scikit-learn, XGBoost, SHAP, Flask, Tailwind CSS (CDN)

## How It Works
1. **Data**: IBM Telco Customer Churn dataset (7,043 customers, 26.5% churn).
2. **Preprocessing**: fix blank `TotalCharges`, scale numeric features, one-hot encode categoricals.
3. **Feature selection**: `SelectKBest` (ANOVA F-test).
4. **Model**: `GradientBoostingClassifier`, tuned with `RandomizedSearchCV` (20 candidates, 5-fold CV, ROC-AUC).
5. **Threshold selection**: cost-based, using out-of-fold predictions on training data (no test-set leakage).
6. **Serving**: the whole pipeline is saved with joblib and loaded by a Flask app.

## Analysis Notebooks
| Notebook | What it does |
|---|---|
| `notebooks/01_eda.ipynb` | Who churns and why: contract, tenure, services, payment method |
| `notebooks/02_model_comparison.ipynb` | Logistic Regression vs Random Forest vs Gradient Boosting vs XGBoost (all about 0.84 ROC-AUC), plus cost-based threshold selection |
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
pip install -r requirements.txt        # use requirements-notebooks.txt instead to run the notebooks
python train.py     # trains and saves model/churn_model.joblib (about 1-2 minutes)
python app.py       # open http://127.0.0.1:5000  (set FLASK_DEBUG=1 for debug mode)
```
The trained model file is not committed: a saved scikit-learn model only loads on the same library version, so `train.py` rebuilds it for your environment. Run it before `app.py` and before the SHAP notebook.

## Future Improvements
- Show SHAP reasons for each prediction inside the web app
- Handle class imbalance with SMOTE or class weights
- Deploy on Render
