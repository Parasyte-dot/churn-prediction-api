# Customer Churn Prediction API

Predicts whether a telecom customer is likely to churn, based on the
ConnectTel churn dataset. Started as a Colab notebook project, fixed it up
and turned it into an actual API you can hit.

## What's in here

- `train.py` - trains the model, saves it as .pkl files
- `app.py` - FastAPI app that loads the model and serves predictions
- `requirements.txt` - deps

## Model

Logistic Regression + SMOTE (for handling class imbalance). Went with LR
over XGBoost because it's lighter to deploy on free hosting and the SHAP
explanations are cleaner.

- AUC-ROC: 0.828
- Recall: 70% (catches 263/374 churners in test set)

## A couple of things I had to fix from the original notebook

1. **Data leakage** - original version scaled the whole dataset before
   splitting into train/test, which leaks test info into training. Fixed
   by splitting first, fitting the scaler only on train.

2. **Single prediction bug** - `pd.get_dummies()` doesn't work right when
   you're encoding just one row (a category with only one value produces
   zero dummy columns). Took me a while to catch this - the API kept
   returning near-0 probability for obviously high-risk customers. Fixed
   with manual encoding that matches the training columns exactly.

## Running it

```bash
pip install -r requirements.txt
python train.py
uvicorn app:app --reload
```

Then go to `http://127.0.0.1:8000/docs` to test it.

## Deploying (free)

Using Render.com free tier:
- Build command: `pip install -r requirements.txt && python train.py`
- Start command: `uvicorn app:app --host 0.0.0.0 --port $PORT`
- Instance: Free

Cold starts after 15 min of no traffic (takes ~30s to wake up), but that's
fine for a portfolio project.

## Example request

```bash
curl -X POST https://your-app.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
    "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No", "StreamingMovies": "No",
    "Contract": "Month-to-month", "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
    "MonthlyCharges": 90.5, "TotalCharges": 181.0
  }'
```

Returns something like:
```json
{"churn_prediction": 0, "churn_probability": 0.4031, "risk_level": "Medium"}
```
