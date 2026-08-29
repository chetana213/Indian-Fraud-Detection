import requests


BASE_URL = "http://127.0.0.1:8000"


def evaluate(transaction):
    response = requests.post(
        f"{BASE_URL}/api/v1/evaluate-risk",
        json=transaction
    )

    print("\n" + "=" * 70)
    print("TRANSACTION")
    print("=" * 70)
    print(transaction)

    print("\nSTATUS:", response.status_code)

    if response.status_code == 200:
        result = response.json()

        print("Risk Score :", result["risk_score"])
        print("Decision   :", result["decision"])
        print("Engine     :", result["engine"])

        print("Risk Factors:")
        for factor in result["risk_factors"]:
            print(" -", factor)

        if "thresholds" in result:
            print("Thresholds :", result["thresholds"])

        return result

    print("ERROR:", response.text)
    return None


# ============================================================
# 1. LOW-RISK TRANSACTION
# ============================================================

low_risk = {
    "amount": 450,
    "customer_age": 25,
    "location": "Hyderabad",
    "card_type": "Visa",
    "purchase_category": "Grocery",
    "hour": 14
}


# ============================================================
# 2. MEDIUM-RISK TRANSACTION
# ============================================================

medium_risk = {
    "amount": 85000,
    "customer_age": 70,
    "location": "Hyderabad",
    "card_type": "Rupay",
    "purchase_category": "Electronics",
    "hour": 22
}


# ============================================================
# 3. HIGH-RISK TRANSACTION
# ============================================================

high_risk = {
    "amount": 195000,
    "customer_age": 70,
    "location": "Hyderabad",
    "card_type": "Rupay",
    "purchase_category": "Electronics",
    "hour": 2
}


# ============================================================
# 4. COMPLIANCE POLICY BREACH
# ============================================================

policy_breach = {
    "amount": 250000,
    "customer_age": 42,
    "location": "Bangalore",
    "card_type": "MasterCard",
    "purchase_category": "Digital",
    "hour": 2
}


print("\n")
print("=" * 70)
print("AI RISK MANAGER - ROUTING VALIDATION")
print("=" * 70)

evaluate(low_risk)
evaluate(medium_risk)
evaluate(high_risk)
evaluate(policy_breach)

print("\n")
print("=" * 70)
print("ROUTING VALIDATION COMPLETED")
print("=" * 70)