"""
dataset_generator.py
====================

This script generates a synthetic diabetes dataset
for Machine Learning training.

Output:
    data/diabetes.csv
"""

# ─────────────────────────────────────────────────────────────
# IMPORT LIBRARIES
# ─────────────────────────────────────────────────────────────

import pandas as pd
import numpy as np
import os

# ─────────────────────────────────────────────────────────────
# RANDOM SEED
# ─────────────────────────────────────────────────────────────

np.random.seed(42)

# ─────────────────────────────────────────────────────────────
# NUMBER OF RECORDS
# ─────────────────────────────────────────────────────────────

n = 768

# ─────────────────────────────────────────────────────────────
# GENERATE RANDOM DATA
# ─────────────────────────────────────────────────────────────

data = {

    # Number of pregnancies
    'Pregnancies': np.random.randint(0, 17, n),

    # Glucose level
    'Glucose': np.random.randint(44, 199, n),

    # Blood pressure
    'BloodPressure': np.random.randint(24, 122, n),

    # Skin thickness
    'SkinThickness': np.random.randint(7, 99, n),

    # Insulin level
    'Insulin': np.random.randint(14, 846, n),

    # Body Mass Index
    'BMI': np.round(
        np.random.uniform(18.0, 67.1, n),
        1
    ),

    # Diabetes pedigree score
    'DiabetesPedigreeFunction': np.round(
        np.random.uniform(0.078, 2.42, n),
        3
    ),

    # Age
    'Age': np.random.randint(21, 81, n),
}

# ─────────────────────────────────────────────────────────────
# CREATE DIABETES PROBABILITY
# ─────────────────────────────────────────────────────────────

glucose = np.array(data['Glucose'])

bmi = np.array(data['BMI'])

age = np.array(data['Age'])

# Logistic probability function
probability = 1 / (
    1 + np.exp(
        -(0.03 * glucose +
          0.05 * bmi +
          0.02 * age - 8)
    )
)

# ─────────────────────────────────────────────────────────────
# GENERATE TARGET COLUMN
# ─────────────────────────────────────────────────────────────

outcome = (
    np.random.rand(n) < probability
).astype(int)

data['Outcome'] = outcome

# ─────────────────────────────────────────────────────────────
# CREATE DATAFRAME
# ─────────────────────────────────────────────────────────────

df = pd.DataFrame(data)

# ─────────────────────────────────────────────────────────────
# CREATE DATA FOLDER
# ─────────────────────────────────────────────────────────────

os.makedirs("data", exist_ok=True)

# ─────────────────────────────────────────────────────────────
# SAVE CSV FILE
# ─────────────────────────────────────────────────────────────

csv_path = "data/diabetes.csv"

df.to_csv(csv_path, index=False)

# ─────────────────────────────────────────────────────────────
# DISPLAY OUTPUT
# ─────────────────────────────────────────────────────────────

print("\n✅ Dataset Generated Successfully!")

print(f"\n📁 File Saved At:")
print(csv_path)

print(f"\n📊 Total Rows: {len(df)}")

print(f"🩺 Diabetic Cases: {df['Outcome'].sum()}")

print(f"💚 Non-Diabetic Cases: {(df['Outcome'] == 0).sum()}")

print("\n🎉 Dataset Ready For ML Training!")