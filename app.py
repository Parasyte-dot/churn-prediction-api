"""
Customer Churn Prediction — FastAPI Service
Run locally: uvicorn app:app --reload
Test docs at: http://127.0.0.1:8000/docs
"""
from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib

app = FastAPI(title="Customer Churn Prediction API")

# ---------- Load artifacts once at startup ----------
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")
feature_columns = joblib.load("feature_columns.pkl")
numerical_features = joblib.load("numerical_features.pkl")


class Customer(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float


@app.get("/")
def home():
    return {"status": "ok", "message": "Churn prediction API is running"}


@app.post("/predict")
def predict(customer: Customer):
    data = customer.model_dump()
    df = pd.DataFrame([data])

    # ---- same feature engineering as training ----
    service_columns = ['PhoneService', 'InternetService', 'OnlineSecurity',
                        'OnlineBackup', 'DeviceProtection', 'TechSupport',
                        'StreamingTV', 'StreamingMovies']

    df['TotalChargesPerTenure'] = df['TotalCharges'] / (df['tenure'] + 1)
    df['ServiceCount'] = df[service_columns].apply(
        lambda row: sum(row.isin(['Yes', 'DSL', 'Fiber optic'])), axis=1
    )
    df['IsNewCustomer'] = (df['tenure'] < 12).astype(int)

    # Manual one-hot encoding — pd.get_dummies is unreliable on a single row
    # (a column with only one observed value produces no dummy columns at all,
    # since drop_first removes the only level). We instead build every dummy
    # column the model expects and set 1 where it matches the input value.
    numeric_cols = ['SeniorCitizen', 'tenure', 'MonthlyCharges', 'TotalCharges',
                     'TotalChargesPerTenure', 'ServiceCount', 'IsNewCustomer']
    df_encoded = df[numeric_cols].copy()

    categorical_cols = ['gender', 'Partner', 'Dependents', 'PhoneService', 'MultipleLines',
                         'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
                         'TechSupport', 'StreamingTV', 'StreamingMovies', 'Contract',
                         'PaperlessBilling', 'PaymentMethod']

    for dummy_col in feature_columns:
        if dummy_col in numeric_cols:
            continue
        # dummy_col looks like "InternetService_Fiber optic" — split on the first
        # underlying categorical column name it starts with
        for cat_col in categorical_cols:
            prefix = cat_col + "_"
            if dummy_col.startswith(prefix):
                value = dummy_col[len(prefix):]
                df_encoded[dummy_col] = int(data.get(cat_col) == value)
                break

    # align columns to exactly what the model was trained on (safety net)
    df_encoded = df_encoded.reindex(columns=feature_columns, fill_value=0)

    # scale numerical features using the SAVED scaler (not refit)
    df_encoded[numerical_features] = scaler.transform(df_encoded[numerical_features])
    df_encoded = df_encoded.fillna(0)

    prob = model.predict_proba(df_encoded)[0, 1]
    prediction = int(prob >= 0.5)

    return {
        "churn_prediction": prediction,
        "churn_probability": round(float(prob), 4),
        "risk_level": "High" if prob >= 0.7 else "Medium" if prob >= 0.4 else "Low"
    }
