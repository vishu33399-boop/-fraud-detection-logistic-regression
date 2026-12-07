import os

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_curve, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import CAT_COLS, NUM_COLS, add_features

DATA_PATH = "data/transactions.csv"
MODEL_PATH = "model/fraud_model.pkl"

print("Data load ho raha hai...")
df = pd.read_csv(DATA_PATH)
print("Rows:", len(df), "| Fraud rows:", int(df["isFraud"].sum()))

X = add_features(df)
y = df["isFraud"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

preprocess = ColumnTransformer([
    ("num", StandardScaler(), NUM_COLS),
    ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
])

model = Pipeline([
    ("pre", preprocess),
    # Fraud rows bahut kam hote hain, isliye class_weight="balanced"
    ("clf", LogisticRegression(class_weight="balanced", max_iter=1000)),
])

print("Training...")
model.fit(X_train, y_train)

proba = model.predict_proba(X_test)[:, 1]
print("ROC-AUC:", round(roc_auc_score(y_test, proba), 4))

# Best threshold dhoondo (F1 ke hisaab se), sirf 0.5 pe depend mat karo
prec, rec, thr = precision_recall_curve(y_test, proba)
f1 = 2 * prec * rec / (prec + rec + 1e-9)
best_threshold = float(thr[np.argmax(f1[:-1])])
print("Best threshold:", round(best_threshold, 4))

pred = (proba >= best_threshold).astype(int)
print(confusion_matrix(y_test, pred))
print(classification_report(y_test, pred, digits=4))

os.makedirs("model", exist_ok=True)
joblib.dump({"model": model, "threshold": best_threshold}, MODEL_PATH)
print("Model saved:", MODEL_PATH)