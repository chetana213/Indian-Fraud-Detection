import os
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="Razorpay AI Risk Manager API", version="1.0.0")

ARTIFACTS_DIR = "artifacts"
MODEL_PATH = os.path.join(ARTIFACTS_DIR, "fraud_model.joblib")
COLS_PATH = os.path.join(ARTIFACTS_DIR, "feature_columns.joblib")

# Load artifacts on startup
if not os.path.exists(MODEL_PATH) or not os.path.exists(COLS_PATH):
    raise RuntimeError("Model artifacts not found. Run src/train.py before launching API.")

model = joblib.load(MODEL_PATH)
expected_columns = joblib.load(COLS_PATH)

class TransactionPayload(BaseModel):
    amount: float = Field(..., example=85000.0)
    customer_age: float = Field(..., example=70.0)
    location: str = Field(..., example="Hyderabad")
    card_type: str = Field(..., example="Rupay")
    purchase_category: str = Field(..., example="Electronics")
    hour: int = Field(14, ge=0, le=23, example=22)

@app.post("/api/v1/evaluate-risk")
def evaluate_risk(payload: TransactionPayload):
    try:
        # Convert payload to DataFrame
        data = pd.DataFrame([payload.model_dump()])
        
        # One-hot encode matching training scheme
        data_encoded = pd.get_dummies(data, columns=['location', 'card_type', 'purchase_category'], drop_first=True)
        data_aligned = data_encoded.reindex(columns=expected_columns, fill_value=0)
        
        # Inference
        fraud_prob = float(model.predict_proba(data_aligned)[0][1])
        risk_score = round(fraud_prob * 100, 2)
        
        # Multi-tier decision boundary
        if risk_score > 70.0:
            action = "BLOCK"
            reason = "High probability anomaly exceeding maximum risk threshold."
        elif risk_score >= 25.0:
            action = "TRIGGER_2FA"
            reason = "Suspicious transaction velocity or demographic profile deviation."
        else:
            action = "ALLOW"
            reason = "Transaction parameters within normal risk tolerance."
            
        return {
            "status": "SUCCESS",
            "risk_score": risk_score,
            "decision": action,
            "explanation": reason
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
def health_check():
    return {"status": "healthy", "service": "AI Risk Engine"}