"""Train our final model (Random Forest, 500 trees) and save it for the app.

Same data, preprocessing, split and model as Team_21_Week3_Modelling.ipynb.
Run once:  python train_model.py   ->  creates model.joblib
"""

import joblib
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler

from preprocessing import CATEGORICAL, NUM_COLS, RAW_FEATURES, add_features

# 1. Load the data, "?" = missing value (cell 2)
cols = RAW_FEATURES + ["num"]
df = pd.read_csv("processed.cleveland.data", header=None,
                 names=cols, na_values="?")

# 2. Drop the 6 rows with missing ca / thal (cell 6)
df = df.dropna(subset=["ca", "thal"])

# 3. Binary target: 0 = no heart disease, 1 = heart disease (cell 9)
df["target"] = (df["num"] > 0).astype(int)

# 4. New features + log transformation (cells 20-25)
df_clean = add_features(df)

# 5. One-hot encoding (cell 26)
df_clean = pd.get_dummies(df_clean, columns=CATEGORICAL,
                          drop_first=True, dtype=int)

# 6. Train/test split 80/20 (cell 27)
X = df_clean.drop(columns=["num", "target"])
y = df_clean["target"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 7. Scaling: fit on train only, 8 numeric columns (cell 28)
scaler = StandardScaler()
X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()
X_train_scaled[NUM_COLS] = scaler.fit_transform(X_train[NUM_COLS])
X_test_scaled[NUM_COLS] = scaler.transform(X_test[NUM_COLS])

# 8. Random Forest with 500 trees (cells 46-48)
model = RandomForestClassifier(random_state=67, n_estimators=500)
model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)
print(classification_report(y_test, y_pred))
print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))
cv = cross_val_score(model, X_train_scaled, y_train, cv=5)
print(f"5-fold CV: {cv.mean():.3f} ± {cv.std():.3f}")

# 9. Save the model, the fitted scaler and the column order in one file
joblib.dump({
    "model": model,
    "scaler": scaler,
    "feature_columns": list(X.columns),
    "num_cols": NUM_COLS,
    "sklearn_version": sklearn.__version__,
}, "model.joblib")
print("Saved model.joblib with scikit-learn", sklearn.__version__)
