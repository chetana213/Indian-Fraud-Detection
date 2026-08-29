from fastapi.testclient import TestClient
from app import app

client = TestClient(app)

def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"

def test_rule_guardrail_block():
    # Transaction exceeding ₹2,00,000 policy limit
    payload = {
        "amount": 250000.0,
        "customer_age": 35,
        "location": "Hyderabad",
        "card_type": "Visa",
        "purchase_category": "Electronics",
        "hour": 14
    }
    response = client.post("/api/v1/evaluate-risk", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["decision"] == "BLOCK"
    assert data["engine"] == "RULE_GUARDRAIL"

def test_batch_simulation():
    batch = {
        "transactions": [
            {
                "amount": 500.0,
                "customer_age": 24,
                "location": "Hyderabad",
                "card_type": "Visa",
                "purchase_category": "Grocery",
                "hour": 12
            },
            {
                "amount": 250000.0,
                "customer_age": 45,
                "location": "Mumbai",
                "card_type": "MasterCard",
                "purchase_category": "Digital",
                "hour": 3
            }
        ]
    }
    response = client.post("/api/v1/simulate-batch", json=batch)
    assert response.status_code == 200
    summary = response.json()["summary"]
    assert summary["total_transactions_processed"] == 2
    assert summary["potential_fraud_prevented_inr"] == 250000.0