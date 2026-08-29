import os
import sys
import joblib
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

# =========================================================
# PATH CONFIGURATION
# =========================================================

ROOT_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

SRC_DIR = os.path.join(ROOT_DIR, "src")

if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from preprocess_banksim import prepare_features


# =========================================================
# MODEL CONFIGURATION
# =========================================================

MODEL_PATH = os.path.join(
    ROOT_DIR,
    "artifacts",
    "banksim_fraud_model.joblib"
)


# =========================================================
# LOAD MODEL
# =========================================================

saved_model = joblib.load(MODEL_PATH)

model = saved_model["model"]
feature_columns = saved_model["feature_columns"]


# =========================================================
# FASTAPI APPLICATION
# =========================================================

app = FastAPI(
    title="AI Risk Manager",
    description="BankSim transaction fraud risk assessment API",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# =========================================================
# REQUEST MODEL
# =========================================================

class Transaction(BaseModel):

    step: int
    amount: float
    age: str
    gender: str
    category: str


# =========================================================
# HEALTH CHECK
# =========================================================

@app.get("/")
def home():

    return {
        "application": "AI Risk Manager",
        "status": "running",
        "model": "BankSim Random Forest"
    }


# =========================================================
# RISK PREDICTION
# =========================================================

@app.post("/predict")
def predict(transaction: Transaction):

    # -----------------------------------------------------
    # Create DataFrame
    # -----------------------------------------------------

    df = pd.DataFrame([
        {
            "step": transaction.step,
            "amount": transaction.amount,
            "age": transaction.age,
            "gender": transaction.gender,
            "category": transaction.category,
            "fraud": 0
        }
    ])

    # -----------------------------------------------------
    # Use existing preprocessing
    # -----------------------------------------------------

    X, _ = prepare_features(df)

    # -----------------------------------------------------
    # Ensure exactly the same 31 features
    # -----------------------------------------------------

    X = X.reindex(
        columns=feature_columns,
        fill_value=0
    )

    # -----------------------------------------------------
    # Predict probability
    # -----------------------------------------------------

    fraud_probability = model.predict_proba(X)[0][1]

    risk_score = fraud_probability * 100

    # -----------------------------------------------------
    # Three-tier routing
    # -----------------------------------------------------

    if fraud_probability < 0.05:

        decision = "ALLOW"
        risk_level = "LOW"

    elif fraud_probability < 0.10:

        decision = "TRIGGER_2FA"
        risk_level = "MEDIUM"

    else:

        decision = "BLOCK"
        risk_level = "HIGH"

    # -----------------------------------------------------
    # Return response
    # -----------------------------------------------------

    return {
        "fraud_probability": round(
            fraud_probability, 4
        ),
        "risk_score": round(
            risk_score, 2
        ),
        "risk_level": risk_level,
        "decision": decision
    }