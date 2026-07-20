# Customer Churn Prediction — Production Setup (₹0 cost)

## What changed from the notebook

1. **Data leakage fixed** — the original notebook fit `StandardScaler` on the
   full dataset before splitting into train/test. That leaks test-set
   statistics into training. Now: split first, `scaler.fit_transform()` on
   train only, `scaler.transform()` on test.
2. **SMOTE applied to training data only** — never balance the test set,
   or your evaluation numbers become fake.
3. **Categorical encoding made deterministic** — `pd.get_dummies()` breaks
   on a single row (a column with only one observed value produces zero
   dummy columns, since `drop_first` removes the only level). The API
   builds every dummy column manually so single-customer predictions are
   reliable.
4. **Model + preprocessing saved as artifacts** (`model.pkl`, `scaler.pkl`,
   `feature_columns.pkl`, `numerical_features.pkl`) so the API doesn't
   retrain on every request — it just loads and predicts.

## Files

- `train.py` — run once to train the model and produce the `.pkl` artifacts
- `app.py` — FastAPI service that loads the artifacts and serves `/predict`
- `requirements.txt` — dependencies

## Run locally

```bash
pip install -r requirements.txt
python train.py          # creates model.pkl, scaler.pkl, etc.
uvicorn app:app --reload # starts API at http://127.0.0.1:8000
```

Test it at `http://127.0.0.1:8000/docs` — FastAPI gives you a free
interactive test UI, no Postman needed.

## Deploy for free (pick one)

### Option A: Render.com (recommended — easiest)
1. Push this folder to a GitHub repo.
2. On Render.com → New → Web Service → connect the repo.
3. Build command: `pip install -r requirements.txt && python train.py`
4. Start command: `uvicorn app:app --host 0.0.0.0 --port $PORT`
5. Free tier: sleeps after 15 min idle, wakes on next request (~30-50s cold start). Fine for a portfolio/demo project.

### Option B: Hugging Face Spaces (also free, ML-friendly)
1. Create a new Space → SDK: Docker (or Gradio/FastAPI template).
2. Push the same files. HF Spaces free tier has no sleep-timer surprises
   and is commonly used for ML demos — good if you want it linked from
   a resume/portfolio.

### Option C: Railway.app free tier
Similar to Render — connect repo, same build/start commands. Free usage
credit resets monthly; fine for low-traffic demo use.

**Do not pay for any tier.** All three have a genuine free plan sufficient
for a portfolio project with occasional traffic. If a plan asks for a card
upfront, skip it — use one of the others.

## Using the API

```bash
curl -X POST https://your-deployed-url/predict \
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

Response:
```json
{"churn_prediction": 0, "churn_probability": 0.4031, "risk_level": "Medium"}
```

## For your resume/portfolio

You can honestly say: "Deployed churn prediction model as a REST API
(FastAPI) with proper train/test isolation to prevent data leakage,
hosted on [Render/HF Spaces] free tier." That leakage fix is a real,
interview-worthy detail — most beginner projects get it wrong exactly
like the original notebook did.
