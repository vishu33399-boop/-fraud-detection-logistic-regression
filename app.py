import os

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

from features import add_features

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
bundle = joblib.load(os.path.join(BASE_DIR, "model", "fraud_model.pkl"))
model = bundle["model"]
THRESHOLD = bundle["threshold"]

NUM_FIELDS = ["amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]
TYPES = ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"]


def predict_one(data):
    row = {"type": str(data["type"]).upper()}
    for f in NUM_FIELDS:
        row[f] = float(data[f])
    X = add_features(pd.DataFrame([row]))
    p = float(model.predict_proba(X)[0, 1])
    return {"fraud_probability": round(p, 4), "is_fraud": int(p >= THRESHOLD)}


@app.route("/")
def home():
    return render_template("index.html", types=TYPES, form={}, result=None)


@app.route("/predict", methods=["POST"])
def predict():
    # JSON API (Postman / doosre apps ke liye)
    if request.is_json:
        try:
            return jsonify(predict_one(request.get_json()))
        except (KeyError, ValueError, TypeError) as e:
            return jsonify({"error": f"Galat input: {e}"}), 400

    # HTML form
    try:
        result = predict_one(request.form)
        error = None
    except (KeyError, ValueError) as e:
        result, error = None, f"Galat input: {e}"
    return render_template("index.html", types=TYPES, form=request.form, result=result, error=error)


@app.route("/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    app.run(debug=True)