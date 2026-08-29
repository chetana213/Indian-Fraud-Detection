import os
import sys
import joblib
import pandas as pd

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
# MODEL PATH
# =========================================================

MODEL_PATH = os.path.join(
    ROOT_DIR,
    "artifacts",
    "banksim_fraud_model.joblib"
)


# =========================================================
# LOAD MODEL
# =========================================================

def load_model():

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Trained model not found at: {MODEL_PATH}"
        )

    saved_model = joblib.load(MODEL_PATH)

    model = saved_model["model"]
    feature_columns = saved_model["feature_columns"]

    return model, feature_columns


# =========================================================
# PREDICT TRANSACTION RISK
# =========================================================

def predict_transaction(
    step,
    amount,
    age,
    gender,
    category
):

    model, feature_columns = load_model()

    # -----------------------------------------------------
    # Create transaction DataFrame
    # -----------------------------------------------------

    transaction = pd.DataFrame([
        {
            "step": step,
            "amount": amount,
            "age": age,
            "gender": gender,
            "category": category,
            "fraud": 0
        }
    ])

    # -----------------------------------------------------
    # Prepare features using the SAME preprocessing
    # -----------------------------------------------------

    X, _ = prepare_features(transaction)

    # -----------------------------------------------------
    # Make feature structure identical to training
    # -----------------------------------------------------

    X = X.reindex(
        columns=feature_columns,
        fill_value=0
    )

    # -----------------------------------------------------
    # Predict fraud probability
    # -----------------------------------------------------

    fraud_probability = model.predict_proba(X)[0][1]

    risk_score = fraud_probability * 100

    # -----------------------------------------------------
    # Three-tier risk routing
    # -----------------------------------------------------

    if fraud_probability < 0.05:

        decision = "ALLOW"

    elif fraud_probability < 0.10:

        decision = "TRIGGER_2FA"

    else:

        decision = "BLOCK"

    # -----------------------------------------------------
    # Return result
    # -----------------------------------------------------

    return {
        "fraud_probability": fraud_probability,
        "risk_score": risk_score,
        "decision": decision
    }


# =========================================================
# TEST
# =========================================================

if __name__ == "__main__":

    print("=" * 70)
    print("BANKSIM - TRANSACTION RISK PREDICTION")
    print("=" * 70)

    # Sample transaction
    result = predict_transaction(
        step=160,
        amount=100.00,
        age="3",
        gender="M",
        category="es_transportation"
    )

    print("\n================ TRANSACTION =================")

    print("Step     : 160")
    print("Amount   : 100.00")
    print("Age      : 3")
    print("Gender   : M")
    print("Category : es_transportation")

    print("\n================ RISK RESULT =================")

    print(
        f"Fraud probability : "
        f"{result['fraud_probability'] * 100:.2f}%"
    )

    print(
        f"Risk score        : "
        f"{result['risk_score']:.2f}/100"
    )

    print(
        f"Decision           : "
        f"{result['decision']}"
    )

    print("\n" + "=" * 70)
    print("PREDICTION COMPLETED")
    print("=" * 70)