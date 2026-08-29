import os
import joblib
import pandas as pd
from typing import List
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(
    title="Razorpay AI Risk Manager Engine",
    version="1.2.0",
    description="Real-time fraud anomaly scoring and dynamic explainability engine for Indian transactions."
)

ARTIFACTS_DIR = "artifacts"
MODEL_PATH = os.path.join(ARTIFACTS_DIR, "fraud_model.joblib")
COLS_PATH = os.path.join(ARTIFACTS_DIR, "feature_columns.joblib")

# Ensure models are loaded safely on startup
if not os.path.exists(MODEL_PATH) or not os.path.exists(COLS_PATH):
    raise RuntimeError("Model artifacts not found. Please run 'python src/train.py' first.")

model = joblib.load(MODEL_PATH)
expected_columns = joblib.load(COLS_PATH)

# ==========================================
# PYDANTIC V2 SCHEMAS
# ==========================================

class TransactionPayload(BaseModel):
    amount: float = Field(..., description="Transaction amount in INR", examples=[85000.0])
    customer_age: float = Field(..., description="Age of customer", examples=[70.0])
    location: str = Field(..., description="Transaction city origin", examples=["Hyderabad"])
    card_type: str = Field(..., description="Card network (Rupay, Visa, MasterCard, etc.)", examples=["Rupay"])
    purchase_category: str = Field(..., description="Merchant category or payment channel", examples=["Electronics"])
    hour: int = Field(14, ge=0, le=23, description="Hour of the day in 24h IST (0-23)", examples=[22])

    model_config = {
        "json_schema_extra": {
            "example": {
                "amount": 85000.0,
                "customer_age": 70.0,
                "location": "Hyderabad",
                "card_type": "Rupay",
                "purchase_category": "Electronics",
                "hour": 22
            }
        }
    }

class BatchPayload(BaseModel):
    transactions: List[TransactionPayload] = Field(
        ..., 
        description="List of transaction payloads for aggregate risk analysis"
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "transactions": [
                    {
                        "amount": 450.0,
                        "customer_age": 25.0,
                        "location": "Hyderabad",
                        "card_type": "Visa",
                        "purchase_category": "Grocery",
                        "hour": 14
                    },
                    {
                        "amount": 95000.0,
                        "customer_age": 68.0,
                        "location": "Surat",
                        "card_type": "Rupay",
                        "purchase_category": "Electronics",
                        "hour": 23
                    },
                    {
                        "amount": 250000.0,
                        "customer_age": 42.0,
                        "location": "Bangalore",
                        "card_type": "MasterCard",
                        "purchase_category": "Digital",
                        "hour": 2
                    }
                ]
            }
        }
    }

# ==========================================
# BUSINESS LOGIC & INFERENCE ENGINE
# ==========================================

def evaluate_single(payload: TransactionPayload) -> dict:
    """Evaluates a single transaction via rule guardrails and balanced ML models."""
    
    # 1. Deterministic Rule Guardrail (Instant compliance override)
    if payload.amount >= 200000.0:
        return {
            "risk_score": 99.0,
            "decision": "BLOCK",
            "risk_factors": ["Exceeds single-transaction ceiling policy (₹2,00,000)"],
            "engine": "RULE_GUARDRAIL"
        }

    # 2. Preprocessing & Feature Alignment
    data = pd.DataFrame([payload.model_dump()])
    data_encoded = pd.get_dummies(data, columns=['location', 'card_type', 'purchase_category'], drop_first=True)
    data_aligned = data_encoded.reindex(columns=expected_columns, fill_value=0)
    
    # 3. Model Inference
    fraud_prob = float(model.predict_proba(data_aligned)[0][1])
    risk_score = round(fraud_prob * 100, 2)
    
    # 4. Dynamic Risk Explainability
    reasons = []
    if payload.amount > 50000:
        reasons.append(f"High transaction ticket size (₹{payload.amount:,.2f})")
    if payload.hour >= 22 or payload.hour <= 5:
        reasons.append(f"High-risk temporal window ({payload.hour}:00 IST)")
    if payload.customer_age > 60:
        reasons.append(f"Elevated demographic vulnerability profile (Age: {int(payload.customer_age)})")
    if not reasons:
        reasons.append("Standard transaction behavioral profile")

    # 5. Multi-Tier Action Routing
    if risk_score >= 70.0:
        action = "BLOCK"
    elif risk_score >= 25.0:
        action = "TRIGGER_2FA"
    else:
        action = "ALLOW"
        
    return {
        "risk_score": risk_score,
        "decision": action,
        "risk_factors": reasons,
        "engine": "BALANCED_RANDOM_FOREST_ML"
    }

# ==========================================
# REST API ENDPOINTS
# ==========================================

@app.get("/")
def root():
    return {
        "message": "Welcome to Razorpay AI Risk Manager Engine",
        "docs": "/docs",
        "health": "/health"
    }

@app.get("/health")
def health_check():
    return {"status": "healthy", "service": "AI Risk Engine"}

@app.post("/api/v1/evaluate-risk")
def evaluate_risk(payload: TransactionPayload):
    try:
        result = evaluate_single(payload)
        return {"status": "SUCCESS", **result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/v1/simulate-batch")
def simulate_batch(batch: BatchPayload):
    try:
        total = len(batch.transactions)
        if total == 0:
            raise HTTPException(status_code=400, detail="Transaction list cannot be empty.")
            
        allowed_count = 0
        challenged_count = 0
        blocked_count = 0
        total_volume_inr = 0.0
        fraud_prevented_inr = 0.0

        for tx in batch.transactions:
            res = evaluate_single(tx)
            total_volume_inr += tx.amount
            
            if res["decision"] == "ALLOW":
                allowed_count += 1
            elif res["decision"] == "TRIGGER_2FA":
                challenged_count += 1
            elif res["decision"] == "BLOCK":
                blocked_count += 1
                fraud_prevented_inr += tx.amount

        return {
            "status": "SUCCESS",
            "summary": {
                "total_transactions_processed": total,
                "total_volume_inr": round(total_volume_inr, 2),
                "potential_fraud_prevented_inr": round(fraud_prevented_inr, 2),
                "approval_rate_pct": round((allowed_count / total) * 100, 2),
                "friction_challenge_rate_pct": round((challenged_count / total) * 100, 2),
                "block_rate_pct": round((blocked_count / total) * 100, 2)
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))