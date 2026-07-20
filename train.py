"""
Customer Churn Prediction — Training Script
Trains Logistic Regression + SMOTE, saves model artifacts for serving.
Run: python train.py
"""
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
from imblearn.over_sampling import SMOTE

DATA_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"

# ---------- 1. Load & clean ----------
df = pd.read_csv(DATA_URL)
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df.dropna(inplace=True)
df.drop('customerID', axis=1, inplace=True)

# ---------- 2. Feature engineering ----------
service_columns = ['PhoneService', 'InternetService', 'OnlineSecurity',
                    'OnlineBackup', 'DeviceProtection', 'TechSupport',
                    'StreamingTV', 'StreamingMovies']

df['TotalChargesPerTenure'] = df['TotalCharges'] / (df['tenure'] + 1)
df['ServiceCount'] = df[service_columns].apply(
    lambda row: sum(row.isin(['Yes', 'DSL', 'Fiber optic'])), axis=1
)
df['IsNewCustomer'] = (df['tenure'] < 12).astype(int)

df['Churn'] = df['Churn'].map({'No': 0, 'Yes': 1})

categorical_cols = ['gender', 'Partner', 'Dependents', 'PhoneService', 'MultipleLines',
                     'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
                     'TechSupport', 'StreamingTV', 'StreamingMovies', 'Contract',
                     'PaperlessBilling', 'PaymentMethod']
df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

X = df_encoded.drop('Churn', axis=1)
y = df_encoded['Churn']

# Save the exact column order the model expects — critical for serving
FEATURE_COLUMNS = X.columns.tolist()

# ---------- 3. Split FIRST, then scale (fixes leakage from the original notebook) ----------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

numerical_features = ['tenure', 'MonthlyCharges', 'TotalCharges',
                       'TotalChargesPerTenure', 'ServiceCount']

scaler = StandardScaler()
X_train[numerical_features] = scaler.fit_transform(X_train[numerical_features])
X_test[numerical_features] = scaler.transform(X_test[numerical_features])  # transform only, no fit

X_train = X_train.fillna(0)
X_test = X_test.fillna(0)

# ---------- 4. Balance with SMOTE (train set only) ----------
smote = SMOTE(random_state=42)
X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)

# ---------- 5. Train final model ----------
model = LogisticRegression(max_iter=1000)
model.fit(X_train_bal, y_train_bal)

# ---------- 6. Evaluate ----------
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print("=" * 60)
print("FINAL MODEL — Logistic Regression + SMOTE")
print("=" * 60)
print(classification_report(y_test, y_pred))
print("AUC-ROC:", round(roc_auc_score(y_test, y_prob), 3))
cm = confusion_matrix(y_test, y_pred)
recall = cm[1, 1] / (cm[1, 0] + cm[1, 1])
print(f"Recall (churners caught): {recall:.3f} ({cm[1,1]}/{cm[1,0]+cm[1,1]})")

# ---------- 7. Save artifacts for serving ----------
joblib.dump(model, "model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(FEATURE_COLUMNS, "feature_columns.pkl")
joblib.dump(numerical_features, "numerical_features.pkl")

print("\nSaved: model.pkl, scaler.pkl, feature_columns.pkl, numerical_features.pkl")
