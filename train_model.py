"""
train_model.py
==============

This script:
1. Loads the diabetes dataset
2. Preprocesses the data
3. Trains Logistic Regression model
4. Evaluates model performance
5. Saves model, scaler, and statistics
"""

# ─────────────────────────────────────────────────────────────
# IMPORT LIBRARIES
# ─────────────────────────────────────────────────────────────

import pandas as pd
import numpy as np
import os
import json
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

# ─────────────────────────────────────────────────────────────
# CREATE PATHS
# ─────────────────────────────────────────────────────────────

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "diabetes.csv"
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models"
)

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "diabetes_model.pkl"
)

SCALER_PATH = os.path.join(
    MODEL_DIR,
    "scaler.pkl"
)

STATS_PATH = os.path.join(
    MODEL_DIR,
    "model_stats.json"
)

# Create models folder if not exists
os.makedirs(MODEL_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────
# LOAD DATASET
# ─────────────────────────────────────────────────────────────

print("\n📂 Loading Dataset...")

df = pd.read_csv(DATA_PATH)

print(f"Dataset Shape: {df.shape}")

print(f"Total Diabetic Cases: {df['Outcome'].sum()}")

print(f"Total Non-Diabetic Cases: {(df['Outcome']==0).sum()}")

# ─────────────────────────────────────────────────────────────
# FEATURES & TARGET
# ─────────────────────────────────────────────────────────────

FEATURES = [
    'Pregnancies',
    'Glucose',
    'BloodPressure',
    'SkinThickness',
    'Insulin',
    'BMI',
    'DiabetesPedigreeFunction',
    'Age'
]

X = df[FEATURES]

y = df['Outcome']

# ─────────────────────────────────────────────────────────────
# SPLIT DATA
# ─────────────────────────────────────────────────────────────

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(f"\nTraining Samples: {len(X_train)}")

print(f"Testing Samples: {len(X_test)}")

# ─────────────────────────────────────────────────────────────
# FEATURE SCALING
# ─────────────────────────────────────────────────────────────

print("\n⚙️ Scaling Features...")

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)

# ─────────────────────────────────────────────────────────────
# TRAIN MODEL
# ─────────────────────────────────────────────────────────────

print("\n🧠 Training Logistic Regression Model...")

model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

model.fit(X_train_scaled, y_train)

print("✅ Model Training Completed!")

# ─────────────────────────────────────────────────────────────
# PREDICTIONS
# ─────────────────────────────────────────────────────────────

y_pred = model.predict(X_test_scaled)

y_proba = model.predict_proba(X_test_scaled)[:, 1]

# ─────────────────────────────────────────────────────────────
# MODEL EVALUATION
# ─────────────────────────────────────────────────────────────

accuracy = accuracy_score(y_test, y_pred)

roc_auc = roc_auc_score(y_test, y_proba)

cm = confusion_matrix(y_test, y_pred)

report = classification_report(y_test, y_pred)

# ─────────────────────────────────────────────────────────────
# PRINT RESULTS
# ─────────────────────────────────────────────────────────────

print("\n📊 MODEL EVALUATION")

print(f"\nAccuracy: {accuracy * 100:.2f}%")

print(f"ROC-AUC Score: {roc_auc:.4f}")

print("\nConfusion Matrix:")

print(cm)

print("\nClassification Report:")

print(report)

# ─────────────────────────────────────────────────────────────
# SAVE MODEL STATS
# ─────────────────────────────────────────────────────────────

stats = {
    "accuracy": round(accuracy * 100, 2),

    "roc_auc": round(roc_auc, 4),

    "confusion_matrix": cm.tolist(),

    "features": FEATURES,

    "train_size": len(X_train),

    "test_size": len(X_test),

    "total_samples": len(df),

    "diabetic_count": int(df['Outcome'].sum()),

    "non_diabetic_count": int((df['Outcome'] == 0).sum())
}

with open(STATS_PATH, "w") as file:
    json.dump(stats, file, indent=4)

# ─────────────────────────────────────────────────────────────
# SAVE MODEL & SCALER
# ─────────────────────────────────────────────────────────────

joblib.dump(model, MODEL_PATH)

joblib.dump(scaler, SCALER_PATH)

# ─────────────────────────────────────────────────────────────
# SUCCESS MESSAGE
# ─────────────────────────────────────────────────────────────

print("\n✅ Files Saved Successfully!")

print(f"\nModel File:")
print(MODEL_PATH)

print(f"\nScaler File:")
print(SCALER_PATH)

print(f"\nStats File:")
print(STATS_PATH)

print("\n🎉 Training Complete!")

print("\nNow Run:")

print("python app.py")