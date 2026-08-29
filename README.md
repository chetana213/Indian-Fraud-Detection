# AI Risk Manager: Real-Time Indian Transaction Fraud & Anomaly Engine

An end-to-end, explainable financial risk engine built to detect fraudulent digital transactions across Indian payment rails (UPI, RuPay, POS, NetBanking). The system combines deterministic rule-based guardrails with a Balanced Random Forest Classifier and dynamic feature attribution to deliver real-time risk scoring, step-up authentication routing, and complete decision transparency.

---

## 📌 Architecture Overview

```mermaid
flowchart TD
    %% Base Theme Styling
    classDef neutral fill:#0f172a,stroke:#38bdf8,stroke-width:2px,color:#f8fafc;
    classDef gate fill:#1e293b,stroke:#f59e0b,stroke-width:2px,color:#f8fafc;
    classDef allow fill:#064e3b,stroke:#10b981,stroke-width:2px,color:#ecfdf5;
    classDef challenge fill:#78350f,stroke:#f59e0b,stroke-width:2px,color:#fffbeb;
    classDef block fill:#7f1d1d,stroke:#ef4444,stroke-width:2px,color:#fef2f2;

    %% Ingestion Stage
    subgraph S1 ["1. INGESTION LAYER"]
        A["<b>Transaction JSON Payload</b><br/>(amount, customer_age, location, card_type, channel, hour)"]:::neutral
        B["<b>FastAPI Microservice</b><br/><code>POST /api/v1/evaluate-risk</code>"]:::neutral
        A --> B
    end

    %% Deterministic Guardrail Stage
    subgraph S2 ["2. DETERMINISTIC COMPLIANCE GUARDRAIL"]
        C{"<b>Rule Check:</b><br/>Amount >= ₹2,00,000?"}:::gate
        D["<b>Compliance Override</b><br/>Instant Policy Breach Rejection"]:::block
        B --> C
        C -- "YES (Policy Breach)" --> D
    end

    %% ML Scoring Stage
    subgraph S3 ["3. BALANCED ML & EXPLAINABILITY ENGINE"]
        E["<b>Feature Alignment & One-Hot Encoding</b><br/>Schema synchronization via saved artifacts"]:::neutral
        F["<b>Balanced Random Forest Model</b><br/>Probability Output: 0.00% – 100.00%"]:::neutral
        G["<b>Dynamic Factor Attribution</b><br/>Extracts ticket size, temporal & demographic signals"]:::neutral
        
        C -- "NO (Pass)" --> E
        E --> F
        F --> G
    end

    %% Action Routing Stage
    subgraph S4 ["4. MULTI-TIER ACTION ROUTING"]
        H{"<b>Calibrated Risk Score</b>"}:::gate
        I["<b>ALLOW</b><br/>Seamless Checkout<br/><i>(Score < 25%)</i>"]:::allow
        J["<b>TRIGGER_2FA</b><br/>Step-Up OTP Challenge<br/><i>(25% <= Score < 70%)</i>"]:::challenge
        K["<b>BLOCK</b><br/>High-Risk Fraud Anomaly<br/><i>(Score >= 70%)</i>"]:::block

        G --> H
        H -- "Low Risk" --> I
        H -- "Borderline Anomaly" --> J
        H -- "Severe Risk" --> K
    end
🚀 Key FeaturesSub-50ms Real-Time Inference: Built on FastAPI with asynchronous support for low-latency transaction scoring.Deterministic Guardrails: Hard compliance limits (e.g., transaction ceiling thresholds of ₹2,00,000) bypass ML inference for instant policy enforcement.Zero Missed Fraud Sensitivity: Calibrated decision threshold catching 100% of test fraud vectors (FN = 0 at 37% threshold).Friction-Minimizing Routing: Instead of blunt binary blocks, borderline anomalies (25%–70% risk) trigger Step-Up 2FA / OTP validation to protect checkout conversion.Dynamic Factor Attribution: Every API response details the exact drivers behind the risk score (ticket size, nocturnal transaction hours, demographic variance).Batch Stress-Testing Endpoint: Built-in POST /api/v1/simulate-batch endpoint for assessing bulk transaction velocity and calculating fraud losses prevented in INR.📊 Model Evaluation & BenchmarksThe model was trained and evaluated on 5,782 transactions with stratified validation:1. Classification Metrics (0.50 Baseline Threshold)Class / Evaluation SlicePrecisionRecallF1-ScoreSupportClass 0 (Legitimate)0.990.970.98993Class 1 (Fraudulent)0.930.970.95453Overall Accuracy——0.971,446Macro Average0.960.970.961,446Weighted Average0.970.970.971,446PR-AUC Score——0.99221,4462. Tuned Threshold Matrix (37% Sensitivity Threshold)MetricCountDescriptionTrue Negatives (TN)562Legitimate transactions passed directlyFalse Positives (FP)431Borderline transactions safely routed to Step-Up 2FAFalse Negatives (FN)0Missed frauds (Zero fraud escape)True Positives (TP)453Fraudulent transactions successfully flagged/intercepted3. Top Feature Signal DriversTransaction Amount (amount): 28.62% importanceCustomer Age (customer_age): 23.51% importanceTransaction Hour (hour): 19.09% importanceChannel Type (purchase_category_POS): 3.61% importanceCard Network (card_type_Visa): 2.87% importance📁 Repository StructurePlaintext├── artifacts/
│   ├── feature_columns.joblib    # Preserved training schema & column order
│   └── fraud_model.joblib        # Serialized Balanced Random Forest artifact
├── data/
│   └── creditcard.csv            # Indian transaction dataset
├── src/
│   ├── __init__.py
│   ├── preprocess.py             # Feature cleaning, encoding & schema alignment
│   ├── train.py                  # Model training & artifact persistence
│   ├── evaluate.py               # PR-AUC, confusion matrix & threshold benchmarking
│   └── explore.py                # EDA and visual distribution scripts
├── tests/
│   └── test_api.py               # Automated pytest integration test suite
├── app.py                        # Production FastAPI microservice
├── requirements.txt              # Environment dependencies
└── README.md                     # Engineering documentation
🛠️ Quickstart Guide1. Clone & Set Up EnvironmentBashgit clone [https://github.com/chetana213/Indian-Fraud-Detection.git](https://github.com/chetana213/Indian-Fraud-Detection.git)
cd Indian-Fraud-Detection
pip install -r requirements.txt
2. Train & Evaluate the PipelineBash# Train the model and save artifacts
python src/train.py

# Run evaluation and view PR-AUC benchmarks
python src/evaluate.py
3. Run Automated Integration TestsBashpython -m pytest tests/
4. Start the API ServiceBashuvicorn app:app --reload --port 8000
Access the interactive Swagger UI at http://127.0.0.1:8000/docs or the health check at http://127.0.0.1:8000/health.🔌 API Reference1. Single Transaction EvaluationEndpoint: POST /api/v1/evaluate-riskContent-Type: application/jsonSample Request:JSON{
  "amount": 85000.0,
  "customer_age": 70.0,
  "location": "Hyderabad",
  "card_type": "Rupay",
  "purchase_category": "Electronics",
  "hour": 22
}
Sample Response:JSON{
  "status": "SUCCESS",
  "risk_score": 49.73,
  "decision": "TRIGGER_2FA",
  "risk_factors": [
    "High transaction ticket size (₹85,000.00)",
    "High-risk temporal window (22:00 IST)",
    "Elevated demographic vulnerability profile (Age: 70)"
  ],
  "engine": "BALANCED_RANDOM_FOREST_ML"
}
2. Batch Stress SimulationEndpoint: POST /api/v1/simulate-batchContent-Type: application/jsonSample Request:JSON{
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
Sample Response:JSON{
  "status": "SUCCESS",
  "summary": {
    "total_transactions_processed": 3,
    "total_volume_inr": 345450.0,
    "potential_fraud_prevented_inr": 250000.0,
    "approval_rate_pct": 33.33,
    "friction_challenge_rate_pct": 33.33,
    "block_rate_pct": 33.33
  }
}
