# AI Risk Manager: Real-Time Indian Transaction Fraud & Anomaly Engine

An end-to-end, explainable financial risk engine designed to detect fraudulent and anomalous digital transactions using a combination of deterministic policy guardrails and a Balanced Random Forest classifier.

The system evaluates transaction-level risk using amount, customer, location, card-network, purchase-category, and temporal signals. It provides real-time risk scoring, multi-tier action routing, transaction-level risk-factor explanations, and batch simulation capabilities.

---

## 📌 Architecture Overview

```mermaid
flowchart TD

    classDef neutral fill:#0f172a,stroke:#38bdf8,stroke-width:2px,color:#f8fafc;
    classDef gate fill:#1e293b,stroke:#f59e0b,stroke-width:2px,color:#f8fafc;
    classDef allow fill:#064e3b,stroke:#10b981,stroke-width:2px,color:#ecfdf5;
    classDef challenge fill:#78350f,stroke:#f59e0b,stroke-width:2px,color:#fffbeb;
    classDef block fill:#7f1d1d,stroke:#ef4444,stroke-width:2px,color:#fef2f2;

    subgraph S1 ["1. INGESTION LAYER"]

        A["Transaction JSON Payload<br/>amount, customer_age, location,<br/>card_type, purchase_category, hour"]:::neutral

        B["FastAPI Microservice<br/>POST /api/v1/evaluate-risk"]:::neutral

        A --> B

    end

    subgraph S2 ["2. DETERMINISTIC POLICY GUARDRAIL"]

        C{"Rule Check:<br/>Amount >= ₹2,00,000?"}:::gate

        D["Compliance Override<br/>Immediate Policy Rejection"]:::block

        B --> C

        C -- "YES" --> D

    end

    subgraph S3 ["3. BALANCED ML & EXPLANATION ENGINE"]

        E["Feature Alignment & One-Hot Encoding<br/>Schema synchronization using saved artifacts"]:::neutral

        F["Balanced Random Forest Model<br/>Fraud Probability: 0%–100%"]:::neutral

        G["Dynamic Risk Factor Explanation<br/>Amount, temporal, demographic & category signals"]:::neutral

        C -- "NO" --> E
        E --> F
        F --> G

    end

    subgraph S4 ["4. MULTI-TIER ACTION ROUTING"]

        H{"Calibrated Risk Score"}:::gate

        I["ALLOW<br/>Seamless Processing<br/>Score < 25%"]:::allow

        J["TRIGGER_2FA<br/>Step-Up OTP Challenge<br/>25% <= Score < 70%"]:::challenge

        K["BLOCK<br/>High-Risk Transaction<br/>Score >= 70%"]:::block

        G --> H

        H -- "Low Risk" --> I
        H -- "Borderline Risk" --> J
        H -- "Severe Risk" --> K

    end
```

---

# 🚀 Key Features

### 1. Real-Time Risk Scoring

FastAPI provides a lightweight REST interface for rapid transaction evaluation and risk scoring.

The system performs:

```text
Transaction Request
        ↓
Input Validation
        ↓
Policy Guardrail
        ↓
Feature Preprocessing
        ↓
Balanced Random Forest
        ↓
Risk Score
        ↓
Action Routing
```

---

### 2. Deterministic Policy Guardrail

Transactions meeting or exceeding the configured policy ceiling of:

**₹2,00,000**

are rejected immediately without invoking the ML model.

This provides a deterministic safety layer for policy enforcement.

```text
Amount >= ₹2,00,000
        ↓
Immediate BLOCK
        ↓
ML inference bypassed
```

---

### 3. Balanced Random Forest Classification

The ML layer uses a Balanced Random Forest classifier to estimate the probability that a transaction belongs to the fraudulent class.

The model output is converted into a percentage-based risk score:

```text
0%   → Lower predicted fraud probability
100% → Higher predicted fraud probability
```

The trained model and feature schema are persisted as artifacts to ensure consistent inference.

---

### 4. Dynamic Risk Factor Explanation

For every evaluated transaction, the API returns human-readable risk factors based on important transaction characteristics.

Examples include:

* High transaction amount
* Very high transaction amount
* High-risk transaction hour
* Elevated demographic risk signal
* Higher-risk purchase category
* Borderline or severe model risk

This provides decision transparency instead of returning only a numerical risk score.

> **Note:** These explanations are rule-based transaction-level risk indicators. They are not per-prediction SHAP/LIME feature-attribution values.

---

### 5. Multi-Tier Risk Routing

Instead of using a simple fraud/not-fraud decision, the system provides three operational outcomes:

|   Risk Score | Decision      | Action                        |
| -----------: | ------------- | ----------------------------- |
|      `< 25%` | `ALLOW`       | Transaction proceeds normally |
| `25% – <70%` | `TRIGGER_2FA` | Step-up OTP/2FA challenge     |
|      `≥ 70%` | `BLOCK`       | Transaction is rejected       |

This approach attempts to balance fraud protection with reduced unnecessary transaction friction.

---

### 6. Batch Stress Simulation

The system provides:

```text
POST /api/v1/simulate-batch
```

for evaluating multiple transactions in one request.

The endpoint reports:

* Total transactions processed
* Total transaction volume
* Total blocked transaction value
* Approval rate
* Step-up challenge rate
* Block rate

The batch endpoint is useful for testing different transaction mixes and observing the behavior of the risk-routing engine.

---

# 📊 Model Evaluation & Benchmarks

The model was trained and evaluated on **5,782 transactions** using stratified validation.

## 1. Classification Metrics — 0.50 Baseline Threshold

| Class / Evaluation Slice | Precision | Recall | F1-Score | Support |
| ------------------------ | --------: | -----: | -------: | ------: |
| Class 0 — Legitimate     |      0.99 |   0.97 |     0.98 |     993 |
| Class 1 — Fraudulent     |      0.93 |   0.97 |     0.95 |     453 |
| Overall Accuracy         |         — |      — | **0.97** |   1,446 |
| Macro Average            |      0.96 |   0.97 |     0.96 |   1,446 |
| Weighted Average         |      0.97 |   0.97 |     0.97 |   1,446 |

**PR-AUC:** `0.992`

The results indicate strong separation between legitimate and fraudulent transactions on the evaluation dataset.

---

## 2. Tuned Threshold Evaluation — 37% Evaluation Threshold

A separate threshold analysis was performed at a **37% classification threshold** to study fraud sensitivity.

| Metric               | Count | Description                                      |
| -------------------- | ----: | ------------------------------------------------ |
| True Negatives (TN)  |   562 | Legitimate transactions classified as legitimate |
| False Positives (FP) |   431 | Legitimate transactions classified as fraud      |
| False Negatives (FN) |     0 | Fraudulent transactions not detected             |
| True Positives (TP)  |   453 | Fraudulent transactions detected                 |

At this evaluation threshold:

```text
FN = 0
TP = 453
```

Therefore, the evaluation split achieved **100% recall / sensitivity** for the fraudulent class.

### Important Threshold Distinction

The **37% threshold is an evaluation/classification threshold** used for sensitivity benchmarking.

It is separate from the production action-routing thresholds:

```text
<25%       → ALLOW
25%–<70%   → TRIGGER_2FA
≥70%       → BLOCK
```

Therefore, the 37% result should not be interpreted as a guarantee that all future fraudulent transactions will be detected.

---

# 📈 Top Feature Signal Drivers

The trained model identified the following major feature signals:

| Feature                                           | Importance |
| ------------------------------------------------- | ---------: |
| Transaction Amount (`amount`)                     |     28.62% |
| Customer Age (`customer_age`)                     |     23.51% |
| Transaction Hour (`hour`)                         |     19.09% |
| Purchase Category — POS (`purchase_category_POS`) |      3.61% |
| Card Network — Visa (`card_type_Visa`)            |      2.87% |

These values represent **model-level feature importance** and should be interpreted separately from the individual transaction risk-factor explanations returned by the API.

---

# 📁 Repository Structure

```text
Indian-Fraud-Detection/
│
├── artifacts/
│   ├── feature_columns.joblib
│   │   └── Preserved training feature schema and column order
│   │
│   └── fraud_model.joblib
│       └── Serialized Balanced Random Forest model
│
├── data/
│   └── creditcard.csv
│       └── Transaction dataset
│
├── src/
│   ├── __init__.py
│   ├── preprocess.py
│   │   └── Feature cleaning, encoding and schema alignment
│   │
│   ├── train.py
│   │   └── Model training and artifact persistence
│   │
│   ├── evaluate.py
│   │   └── Model evaluation, PR-AUC and threshold analysis
│   │
│   └── explore.py
│       └── Exploratory data analysis and visualizations
│
├── tests/
│   └── test_api.py
│       └── Automated API integration tests
│
├── app.py
│   └── FastAPI production inference service
│
├── requirements.txt
│   └── Python dependencies
│
└── README.md
    └── Project documentation
```

---

# 🛠️ Quickstart Guide

## 1. Clone the Repository

```bash
git clone https://github.com/chetana213/Indian-Fraud-Detection.git

cd Indian-Fraud-Detection
```

---

## 2. Install Dependencies

It is recommended to use a virtual environment.

### Windows

```bash
python -m venv venv

venv\Scripts\activate

pip install -r requirements.txt
```

### Linux / macOS

```bash
python3 -m venv venv

source venv/bin/activate

pip install -r requirements.txt
```

---

# 3. Train the Model

Run:

```bash
python src/train.py
```

This trains the Balanced Random Forest model and saves the required artifacts.

Expected artifacts:

```text
artifacts/
├── fraud_model.joblib
└── feature_columns.joblib
```

---

# 4. Evaluate the Model

Run:

```bash
python src/evaluate.py
```

This evaluates the model and reports metrics such as:

* Accuracy
* Precision
* Recall
* F1-score
* PR-AUC
* Confusion matrix
* Threshold performance

---

# 5. Run Automated Tests

Run:

```bash
python -m pytest tests/
```

The test suite validates important API behavior and inference functionality.

---

# 6. Start the FastAPI Service

Run:

```bash
uvicorn app:app --reload --port 8000
```

The API will be available at:

```text
http://127.0.0.1:8000
```

Interactive Swagger documentation:

```text
http://127.0.0.1:8000/docs
```

Health check:

```text
http://127.0.0.1:8000/health
```

---

# 🔌 API Reference

## 1. Single Transaction Evaluation

### Endpoint

```text
POST /api/v1/evaluate-risk
```

### Content-Type

```text
application/json
```

### Sample Request

```json
{
  "amount": 85000.0,
  "customer_age": 70.0,
  "location": "Hyderabad",
  "card_type": "Rupay",
  "purchase_category": "Electronics",
  "hour": 22
}
```

### Sample Response

```json
{
  "status": "SUCCESS",
  "risk_score": 49.73,
  "decision": "TRIGGER_2FA",
  "risk_factors": [
    "High transaction amount (₹85,000.00)",
    "High-risk temporal window (22:00 IST)",
    "Elevated demographic risk signal (Age: 70)"
  ],
  "engine": "BALANCED_RANDOM_FOREST_ML",
  "policy_override": false
}
```

Because the risk score is between 25% and 70%, the transaction is routed to:

```text
TRIGGER_2FA
```

---

# 2. Policy Guardrail Example

A transaction such as:

```json
{
  "amount": 250000.0,
  "customer_age": 42.0,
  "location": "Bangalore",
  "card_type": "MasterCard",
  "purchase_category": "Digital",
  "hour": 2
}
```

exceeds the configured ₹2,00,000 policy ceiling.

Therefore, the deterministic guardrail rejects it before ML inference:

```json
{
  "status": "SUCCESS",
  "risk_score": 100.0,
  "decision": "BLOCK",
  "risk_factors": [
    "Transaction exceeds the ₹2,00,000 policy ceiling"
  ],
  "engine": "RULE_GUARDRAIL",
  "policy_override": true
}
```

---

# 3. Batch Stress Simulation

### Endpoint

```text
POST /api/v1/simulate-batch
```

### Content-Type

```text
application/json
```

### Sample Request

```json
{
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
```

### Sample Response

```json
{
  "status": "SUCCESS",
  "summary": {
    "total_transactions_processed": 3,
    "total_volume_inr": 345450.0,
    "blocked_transaction_value_inr": 250000.0,
    "approval_rate_pct": 33.33,
    "friction_challenge_rate_pct": 33.33,
    "block_rate_pct": 33.33
  }
}
```

### Interpretation

```text
3 transactions
      ↓
1 ALLOW
1 TRIGGER_2FA
1 BLOCK
```

The:

```text
blocked_transaction_value_inr
```

represents the total transaction value intercepted by the engine.

It does **not** mean that the blocked amount has been confirmed to be fraudulent or that this exact amount of fraud loss was prevented.

---

# 🌐 Current Transaction Signals

The current API accepts the following transaction attributes:

| Field               | Description                            |
| ------------------- | -------------------------------------- |
| `amount`            | Transaction amount in INR              |
| `customer_age`      | Customer age                           |
| `location`          | Transaction location                   |
| `card_type`         | Card/network type                      |
| `purchase_category` | Transaction category                   |
| `hour`              | Transaction hour in 24-hour IST format |

The current implementation uses these transaction attributes rather than claiming direct support for specific payment rails.

### Terminology

Payment method/channel and card network are different concepts.

For example:

```text
payment_rail / channel → UPI, POS, NetBanking
card_type              → Visa, RuPay, MasterCard
```

The current project contains `card_type` and `purchase_category` fields but does not expose a dedicated `payment_rail` field.

---

# 🧠 Risk Decision Flow

The complete decision process is:

```text
             Transaction
                  │
                  ▼
       ┌─────────────────────┐
       │ Amount >= ₹2,00,000?│
       └─────────────────────┘
             │          │
            YES         NO
             │           │
             ▼           ▼
          BLOCK      ML Inference
                         │
                         ▼
                    Risk Score
                         │
            ┌────────────┼────────────┐
            ▼            ▼            ▼
          <25%       25%–<70%       >=70%
            │            │            │
            ▼            ▼            ▼
          ALLOW       TRIGGER_2FA    BLOCK
```

---

# 🔍 Explainability Strategy

The system provides two different forms of model transparency.

### Global Model-Level Importance

Used to understand which features were important to the trained model overall:

```text
amount
customer_age
hour
purchase_category
card_type
```

### Transaction-Level Risk Factors

Used to explain characteristics observed in an individual transaction:

```text
High transaction amount
High-risk temporal window
Elevated demographic risk signal
Higher-risk purchase category
```

These should not be interpreted as exact numerical contributions of each feature to an individual prediction.

---

# ⚙️ Technology Stack

| Technology                       | Purpose                    |
| -------------------------------- | -------------------------- |
| Python                           | Core development           |
| Pandas                           | Data preprocessing         |
| Scikit-learn                     | Machine learning           |
| Balanced Random Forest           | Fraud classification       |
| Joblib                           | Model/artifact persistence |
| FastAPI                          | REST API                   |
| Uvicorn                          | ASGI server                |
| Pydantic                         | Request validation         |
| Pytest                           | Automated testing          |
| Matplotlib / visualization tools | Exploratory analysis       |

---

# 🧪 Testing Strategy

The project includes automated integration tests covering the API.

Example test scenarios include:

```text
Health check
      ↓
Valid transaction
      ↓
High-value policy violation
      ↓
ML risk evaluation
      ↓
Decision routing
      ↓
Batch simulation
```

---

# 📊 Performance Interpretation

The reported evaluation metrics describe performance on the available evaluation dataset.

The project should not be interpreted as guaranteeing the same fraud-detection performance on future or production transactions.

In particular:

```text
FN = 0
```

means zero false negatives were observed on the specified evaluation split at the selected 37% threshold.

It does not mean that the production system can guarantee zero missed fraud.

---

# 🚧 Future Enhancements

Potential improvements include:

* Explicit payment-rail classification (`UPI`, `POS`, `NetBanking`, etc.)
* SHAP-based per-transaction feature attribution
* Transaction velocity features
* Historical customer behavior features
* Device fingerprinting
* Merchant risk scoring
* Geographic anomaly detection
* Model calibration monitoring
* Real-time model drift detection
* Redis/Kafka-based transaction streaming
* Authentication service integration for actual OTP/2FA
* Production latency benchmarking
* Model monitoring and retraining pipelines

---

# 🎯 Project Objective

The objective of AI Risk Manager is to demonstrate how a financial fraud detection system can combine:

```text
Deterministic Policies
        +
Machine Learning
        +
Risk Scoring
        +
Explainability
        +
Step-Up Authentication
        +
API-Based Deployment
```

to create a more flexible transaction-risk management workflow than a simple binary fraud classifier.

The system is designed as an engineering and ML demonstration and should be further validated, calibrated, monitored, and security-reviewed before being used for real financial transactions.

---
