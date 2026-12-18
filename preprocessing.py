"""Feature preparation shared by train_model.py and app.py.

These are the same steps as in our notebook (Team_21_Week3_Modelling.ipynb,
cells 20-28), so the app prepares a new patient exactly like the training data.
"""

import numpy as np
import pandas as pd

# The 13 raw input features of the Cleveland Heart Disease dataset
RAW_FEATURES = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
                'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']

# Nominal categorical features -> one-hot encoding (cell 26)
CATEGORICAL = ["cp", "restecg", "slope", "thal"]

# Numeric features that are scaled with StandardScaler (cell 28)
NUM_COLS = ["age", "trestbps", "thalach", "ca",
            "RiskScore", "HR_percent", "chol_log", "oldpeak_log"]


def add_features(df):
    """Feature engineering and log transformation (cells 20, 21, 24, 25)."""
    df = df.copy()

    # RiskScore: +1 for each classic risk factor (cell 20)
    df["RiskScore"] = (
        (df["age"] > 55).astype(int) +
        (df["trestbps"] >= 140).astype(int) +
        (df["chol"] >= 240).astype(int) +
        (df["fbs"] == 1).astype(int)
    )

    # HR_percent: max heart rate relative to the age-predicted maximum (cell 21)
    df["HR_percent"] = df["thalach"] / (220 - df["age"])

    # Log transformation of the right-skewed features (cell 24)
    df["chol_log"] = np.log(df["chol"])
    df["oldpeak_log"] = np.log(df["oldpeak"] + 1)

    # Keep only the log versions (cell 25)
    df = df.drop(columns=["chol", "oldpeak"])
    return df


def prepare_new_patient(patient, feature_columns):
    """Turn one patient's raw inputs into the 20 model features.

    One-hot encoding of a single row cannot use drop_first, so we create all
    dummy columns and then keep exactly the training columns (missing ones = 0).
    """
    row = pd.DataFrame([patient])[RAW_FEATURES].astype(float)
    row = add_features(row)
    row = pd.get_dummies(row, columns=CATEGORICAL, dtype=int)
    row = row.reindex(columns=feature_columns, fill_value=0)
    return row
