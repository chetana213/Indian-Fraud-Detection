import requests


BASE_URL = "http://127.0.0.1:8000"


transactions = [
    {
        "name": "Very Low Risk",
        "amount": 450,
        "customer_age": 25,
        "location": "Hyderabad",
        "card_type": "Visa",
        "purchase_category": "Grocery",
        "hour": 14
    },
    {
        "name": "Low Risk - Different Location",
        "amount": 500,
        "customer_age": 30,
        "location": "Mumbai",
        "card_type": "Visa",
        "purchase_category": "Grocery",
        "hour": 13
    },
    {
        "name": "Low Risk - Digital",
        "amount": 1000,
        "customer_age": 30,
        "location": "Hyderabad",
        "card_type": "Visa",
        "purchase_category": "Digital",
        "hour": 12
    },
    {
        "name": "Medium Risk",
        "amount": 85000,
        "customer_age": 70,
        "location": "Hyderabad",
        "card_type": "Rupay",
        "purchase_category": "Electronics",
        "hour": 22
    },
    {
        "name": "High Risk",
        "amount": 195000,
        "customer_age": 70,
        "location": "Hyderabad",
        "card_type": "Rupay",
        "purchase_category": "Electronics",
        "hour": 2
    },
    {
        "name": "Policy Breach",
        "amount": 250000,
        "customer_age": 42,
        "location": "Bangalore",
        "card_type": "MasterCard",
        "purchase_category": "Digital",
        "hour": 2
    }
]


print()
print("=" * 80)
print("AI RISK MANAGER - MODEL BEHAVIOR ANALYSIS")
print("=" * 80)

for transaction in transactions:

    name = transaction.pop("name")

    response = requests.post(
        f"{BASE_URL}/api/v1/evaluate-risk",
        json=transaction
    )

    print()
    print("-" * 80)
    print(name)
    print("-" * 80)

    print(
        f"Amount: ₹{transaction['amount']:,.2f} | "
        f"Age: {transaction['customer_age']} | "
        f"Location: {transaction['location']} | "
        f"Card: {transaction['card_type']} | "
        f"Category: {transaction['purchase_category']} | "
        f"Hour: {transaction['hour']}"
    )

    if response.status_code == 200:

        result = response.json()

        print(f"Risk Score : {result['risk_score']:.2f}%")
        print(f"Decision   : {result['decision']}")
        print(f"Engine     : {result['engine']}")

    else:
        print("ERROR:", response.text)


print()
print("=" * 80)
print("MODEL BEHAVIOR ANALYSIS COMPLETED")
print("=" * 80)