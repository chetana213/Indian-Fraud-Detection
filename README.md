Absolutely. Below is the **complete `README.md` content in one single code block**, so you can copy it directly into your repository without the Mermaid sections getting scattered.

````markdown
# AI Risk Manager — BankSim Fraud Detection

An end-to-end fraud detection and transaction risk assessment system built using the **BankSim synthetic transaction dataset**.

The project combines a machine learning fraud detection model, chronological evaluation, feature ablation, three-tier risk routing, a FastAPI backend, and a web-based frontend.

The system evaluates a transaction and assigns one of three decisions:

- **ALLOW** — Low risk
- **TRIGGER_2FA** — Medium risk; additional authentication required
- **BLOCK** — High risk; transaction should be rejected

---

## Project Overview

Traditional fraud detection systems often focus only on whether a transaction is fraudulent or legitimate.

This project goes one step further by converting the model's fraud probability into an operational **risk decision**.

The complete pipeline is:

**Transaction → Preprocessing → Random Forest → Fraud Probability → Risk Score → Risk Routing → Frontend Decision**

The model was trained using chronological data rather than a random train/test split to better simulate how a fraud detection system would operate on future transactions.

---

## Key Features

- BankSim transaction fraud detection
- Chronological train/validation/test split
- Random Forest classifier
- Class imbalance handling using `class_weight="balanced"`
- Feature engineering
- Feature ablation study
- Leakage checking
- Model behavior testing
- Validation-based threshold selection
- Three-tier transaction routing
- FastAPI REST API
- Interactive web frontend
- Held-out chronological test evaluation
- Model feature importance analysis
- Reproducible model artifacts

---

## System Architecture

```mermaid
flowchart TD

    A[BankSim Transaction Dataset] --> B[Data Cleaning]

    B --> C[Feature Engineering]

    C --> D[Chronological Data Split]

    D --> E[Training Data]
    D --> F[Validation Data]
    D --> G[Held-out Test Data]

    E --> H[Random Forest Classifier]

    H --> I[Fraud Probability]

    F --> J[Threshold Optimization]

    I --> K[Risk Score]

    J --> L[Production Thresholds]

    K --> M{Risk Routing}

    L --> M

    M -->|< 5%| N[ALLOW]
    M -->|5% - <10%| O[TRIGGER 2FA]
    M -->|>= 10%| P[BLOCK]

    Q[Frontend] --> R[FastAPI /predict]

    R --> C
    R --> H
    H --> I
    I --> K
    K --> M

    M --> R
    R --> Q
````

---

# Machine Learning Pipeline

## 1. Dataset

The project uses the **BankSim synthetic banking transaction dataset**.

The transaction data contains:

* `step`
* `customer`
* `age`
* `gender`
* `merchant`
* `category`
* `amount`
* `fraud`

The dataset contains:

* **594,643 transactions**
* **587,443 legitimate transactions**
* **7,200 fraudulent transactions**

Fraud represents approximately:

**1.211% of all transactions**

This makes the problem highly imbalanced, which is typical of fraud detection problems.

---

# 2. Data Preprocessing

The preprocessing pipeline is implemented in:

```text
src/preprocess_banksim.py
```

The preprocessing performs:

### Data cleaning

* Removes unnecessary quotation marks
* Converts unknown age values
* Normalizes unknown gender values
* Removes location columns that are not used
* Validates the fraud target
* Sorts transactions chronologically

### Feature engineering

Two amount-related features are created:

```text
amount
amount_log
```

Temporal features:

```text
step
step_sin
step_cos
```

Categorical variables are one-hot encoded.

Customer and merchant IDs are deliberately excluded from the model to reduce the possibility of memorization.

---

# 3. Final Feature Set

The final model uses **31 features**.

### Amount features

```text
amount
amount_log
```

### Temporal features

```text
step
step_sin
step_cos
```

### Demographic features

```text
age_0
age_1
age_2
age_3
age_4
age_5
age_6
age_Unknown

gender_F
gender_M
gender_Unknown
```

### Category features

```text
category_es_barsandrestaurants
category_es_contents
category_es_fashion
category_es_food
category_es_health
category_es_home
category_es_hotelservices
category_es_hyper
category_es_leisure
category_es_otherservices
category_es_sportsandtoys
category_es_tech
category_es_transportation
category_es_travel
category_es_wellnessandbeauty
```

---

# 4. Chronological Data Split

Instead of randomly splitting the dataset, transactions are divided according to their `step` value.

```text
Training:
step 0 → 131

Validation:
step 132 → 155

Test:
step 156 → 179
```

Dataset sizes:

```text
Training   : 417,848
Validation : 87,702
Test       : 89,093
```

This approach prevents future transactions from leaking into the training process.

The test set remains completely untouched during feature selection and threshold selection.

---

# 5. Feature Ablation Study

The project includes a dedicated feature ablation study:

```text
tests/banksim_feature_ablation.py
```

The purpose is to determine how much different feature groups contribute to fraud detection.

The evaluated configurations include:

* All features
* All features without `amount_log`
* All features without `step_sin` / `step_cos`
* All features without amount features
* All features without category features
* Amount + Category
* Original features only

The final ablation study showed:

| Model                  | Features | PR-AUC | ROC-AUC | Precision | Recall |     F1 |
| ---------------------- | -------: | -----: | ------: | --------: | -----: | -----: |
| All Features           |       31 | 0.8038 |  0.9925 |    0.6365 | 0.7771 | 0.6998 |
| All - Step Sin/Cos     |       29 | 0.7988 |  0.9919 |    0.6201 | 0.7719 | 0.6877 |
| All - Amount Log       |       30 | 0.7920 |  0.9926 |    0.5824 | 0.7948 | 0.6722 |
| Original Features Only |       28 | 0.7829 |  0.9915 |    0.5757 | 0.7844 | 0.6640 |
| Amount + Category      |       17 | 0.7540 |  0.9897 |    0.4238 | 0.7875 | 0.5510 |
| All - Category         |       16 | 0.6781 |  0.9409 |    0.5548 | 0.6750 | 0.6090 |
| All - Amount Features  |       29 | 0.3830 |  0.9785 |    0.1721 | 0.7917 | 0.2827 |

The complete results are generated in:

```text
artifacts/banksim_feature_ablation_v2.csv
```

The results indicate that **amount and category information are particularly important**, while the complete 31-feature representation provides the strongest overall PR-AUC.

---

# 6. Random Forest Model

The final model is implemented in:

```text
src/train.py
```

The classifier is:

```python
RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)
```

Important configuration:

* 300 trees
* Balanced class weights
* Minimum leaf size of 2
* Random state of 42
* Parallel training

The use of:

```text
class_weight="balanced"
```

helps compensate for the strong imbalance between legitimate and fraudulent transactions.

---

# 7. Validation Performance

The final model achieved the following validation results:

```text
Validation PR-AUC  : 0.8060
Validation ROC-AUC : 0.9925
```

Validation classification results:

```text
                 precision    recall    f1-score

Legitimate          0.9975    0.9951      0.9963

Fraud               0.6379    0.7781      0.7011
```

The validation set was used for selecting the production routing thresholds.

---

# 8. Feature Importance

The most important model features include:

```text
category_es_transportation
amount
amount_log
category_es_sportsandtoys
category_es_health
category_es_food
step
step_sin
step_cos
category_es_hotelservices
category_es_wellnessandbeauty
category_es_travel
category_es_leisure
category_es_otherservices
category_es_home
```

The model therefore relies heavily on transaction amount and transaction category information.

---

# 9. Three-Tier Risk Routing

The model produces a fraud probability between 0 and 1.

This probability is converted into a risk score:

```text
Risk Score = Fraud Probability × 100
```

The application then routes the transaction according to the following thresholds:

| Fraud Probability | Decision    | Risk Level |
| ----------------- | ----------- | ---------- |
| `< 5%`            | ALLOW       | LOW        |
| `5% – <10%`       | TRIGGER_2FA | MEDIUM     |
| `>= 10%`          | BLOCK       | HIGH       |

### ALLOW

The transaction is considered low risk.

```text
Fraud probability < 5%
```

The transaction can proceed normally.

### TRIGGER_2FA

The transaction falls into the medium-risk range.

```text
5% <= fraud probability < 10%
```

Additional authentication such as 2FA can be requested.

### BLOCK

The transaction is considered high risk.

```text
Fraud probability >= 10%
```

The transaction should be blocked.

---

# 10. Threshold Selection

The production thresholds were selected using the **validation dataset only**.

The selected configuration is:

```text
ALLOW threshold : 5%
2FA range       : 5% - 10%
BLOCK threshold : 10%
```

Validation performance for the selected routing configuration:

```text
Fraud capture rate       : 94.27%
Fraud escape rate        : 1.98%

Legitimate approval rate : 92.66%
Legitimate block rate    : 4.61%
```

The test set was not used to select these thresholds.

---

# 11. Final Held-Out Test Results

After the model and thresholds were frozen, the final chronological test set was evaluated.

Test set:

```text
89,093 transactions
960 fraudulent transactions
88,133 legitimate transactions
```

At the standard 0.50 classification threshold:

```text
PR-AUC  : 0.7810
ROC-AUC : 0.9914
```

Fraud classification:

```text
Precision : 0.6504
Recall    : 0.7365
F1        : 0.6908
```

---

# 12. Final Production Routing Results

The frozen 5% / 10% routing thresholds were then evaluated on the untouched chronological test set.

### Decision distribution

```text
ALLOW          81,224  (91.17%)

TRIGGER_2FA     1,421  (1.59%)

BLOCK           6,448  (7.24%)
```

### Fraud routing

```text
Fraud allowed       : 7
Fraud challenged    : 27
Fraud blocked       : 926

Fraud capture rate  : 96.46%
Fraud escape rate   : 0.73%
```

### Legitimate routing

```text
Legitimate allowed     : 81,217
Legitimate challenged  : 1,394
Legitimate blocked     : 5,522

Legitimate approval    : 92.15%
Legitimate friction    : 7.85%
Legitimate block rate  : 6.27%
```

### Overall business metrics

```text
Overall approval rate      : 91.17%
Overall 2FA challenge rate : 1.59%
Overall block rate         : 7.24%

Fraud capture rate         : 96.46%
Fraud escape rate          : 0.73%
```

These results demonstrate the purpose of the risk-routing layer: the system is not simply predicting fraud, but converting model predictions into operational transaction decisions.

---

# 13. FastAPI Backend

The backend is implemented using **FastAPI**.

Main API file:

```text
api/main.py
```

Start the API with:

```bash
uvicorn api.main:app --reload
```

The API runs locally at:

```text
http://127.0.0.1:8000
```

---

# 14. API Endpoints

## Health Check

```http
GET /
```

Example response:

```json
{
  "application": "AI Risk Manager",
  "status": "running",
  "model": "BankSim Random Forest"
}
```

---

## Risk Prediction

```http
POST /predict
```

Example request:

```json
{
  "step": 160,
  "amount": 100,
  "age": "3",
  "gender": "M",
  "category": "es_transportation"
}
```

Example response:

```json
{
  "fraud_probability": 0.0141,
  "risk_score": 1.41,
  "risk_level": "LOW",
  "decision": "ALLOW"
}
```

---

# 15. API Request Flow

```mermaid
sequenceDiagram

    participant U as User
    participant F as Frontend
    participant A as FastAPI
    participant P as Preprocessor
    participant M as Random Forest

    U->>F: Enter transaction details

    F->>A: POST /predict

    A->>P: Prepare transaction features

    P-->>A: 31 model features

    A->>M: predict_proba()

    M-->>A: Fraud probability

    A->>A: Calculate risk score

    A->>A: Apply 5% / 10% thresholds

    A-->>F: Decision + risk level + probability

    F-->>U: Display risk assessment
```

---

# 16. Frontend

The frontend is located in:

```text
frontend/
```

Files:

```text
frontend/
├── index.html
├── style.css
└── script.js
```

The frontend communicates directly with the FastAPI backend.

The user enters:

* Transaction step
* Transaction amount
* Age
* Gender
* Transaction category

The frontend sends these values to:

```text
POST /predict
```

The returned fraud probability and routing decision are then displayed to the user.

---

# 17. Example Risk Decisions

The frontend has been tested with all three production decisions.

### Low Risk

```text
Fraud probability : 1.41%
Risk score        : 1.41 / 100
Decision          : ALLOW
Risk level        : LOW
```

### Medium Risk

```text
Fraud probability : 6.65%
Risk score        : 6.65 / 100
Decision          : TRIGGER_2FA
Risk level        : MEDIUM
```

### High Risk

Example:

```text
Fraud probability : 42.00%
Risk score        : 42.00 / 100
Decision          : BLOCK
Risk level        : HIGH
```

This confirms that the frontend and backend correctly support all three risk-routing outcomes.

---

# 18. Project Structure

```text
ai-risk-manager/
│
├── api/
│   └── main.py
│
├── artifacts/
│   ├── banksim_fraud_model.joblib
│   ├── banksim_data_splits.joblib
│   ├── banksim_evaluation_results.joblib
│   ├── banksim_feature_ablation.csv
│   └── banksim_feature_ablation_v2.csv
│
├── data/
│   ├── banksim_transactions.csv
│   └── banksim_network.csv
│
├── frontend/
│   ├── index.html
│   ├── script.js
│   └── style.css
│
├── src/
│   ├── evaluate.py
│   ├── explore.py
│   ├── predict.py
│   ├── preprocess_banksim.py
│   └── train.py
│
├── tests/
│   ├── audit_banksim.py
│   ├── banksim_feature_ablation.py
│   ├── check_leakage.py
│   ├── inspect_dataset.py
│   ├── test_feature_signal.py
│   ├── test_model_behavior.py
│   └── test_routing_manual.py
│
├── .gitignore
└── README.md
```

> Dataset files and generated model artifacts are excluded from Git using `.gitignore` where appropriate.

---

# 19. Important Scripts

## Preprocessing

```bash
python src/preprocess_banksim.py
```

Checks:

* Dataset loading
* Data cleaning
* Feature generation
* Missing values
* Final feature matrix

---

## Model Training

```bash
python src/train.py
```

Performs:

1. Dataset loading
2. Chronological splitting
3. Feature preparation
4. Random Forest training
5. Validation evaluation
6. Feature importance analysis
7. Model serialization

---

## Model Evaluation

```bash
python src/evaluate.py
```

Performs:

1. Loading the trained model
2. Loading validation/test data
3. Validation-based threshold optimization
4. Production routing selection
5. Final held-out test evaluation
6. Fraud capture analysis
7. Legitimate transaction analysis
8. Business metric calculation

---

## Single Transaction Prediction

```bash
python src/predict.py
```

Allows a transaction to be evaluated from the command line.

---

## Feature Ablation

```bash
python tests/banksim_feature_ablation.py
```

Evaluates the contribution of different feature groups.

---

## Leakage Check

```bash
python tests/check_leakage.py
```

Used to verify that target-derived information is not improperly included in the model features.

---

## Dataset Inspection

```bash
python tests/inspect_dataset.py
```

Used to inspect the BankSim dataset structure and contents.

---

## Feature Signal Testing

```bash
python tests/test_feature_signal.py
```

Tests whether the selected features provide meaningful fraud-detection signal.

---

## Model Behavior Testing

```bash
python tests/test_model_behavior.py
```

Checks model behavior across transactions and probability outputs.

---

## Manual Routing Testing

```bash
python tests/test_routing_manual.py
```

Used to manually verify the three-tier routing logic.

---

# 20. Running the Complete Application

## Step 1 — Install dependencies

Install the required Python packages:

```bash
pip install pandas numpy scikit-learn joblib fastapi uvicorn
```

---

## Step 2 — Train the model

```bash
python src/train.py
```

This creates the trained model artifact.

---

## Step 3 — Evaluate the model

```bash
python src/evaluate.py
```

This evaluates the frozen model and production thresholds.

---

## Step 4 — Start FastAPI

```bash
uvicorn api.main:app --reload
```

The backend will be available at:

```text
http://127.0.0.1:8000
```

---

## Step 5 — Open the frontend

Open:

```text
frontend/index.html
```

in a browser.

The frontend sends prediction requests to the FastAPI server.

---

# 21. API Documentation

FastAPI automatically provides interactive API documentation.

After starting the server, open:

```text
http://127.0.0.1:8000/docs
```

The Swagger interface can be used to test:

```text
GET /
```

and:

```text
POST /predict
```

---

# 22. Design Decisions

## Why chronological splitting?

Random splitting can allow information from future transactions to appear in training data.

A chronological split better represents the real-world situation:

```text
Past transactions → Training
Later transactions → Validation
Future transactions → Test
```

---

## Why PR-AUC?

The dataset is highly imbalanced, with fraud representing only about 1.2% of transactions.

PR-AUC is therefore particularly useful because it focuses on the relationship between precision and recall for the minority fraud class.

ROC-AUC is also reported as an additional metric.

---

## Why class weighting?

Fraudulent transactions are much less frequent than legitimate transactions.

The Random Forest therefore uses:

```python
class_weight="balanced"
```

to give more importance to the minority fraud class.

---

## Why three-tier routing?

A binary:

```text
Fraud / Not Fraud
```

decision is often too simplistic for a transaction risk system.

The three-tier design provides:

```text
LOW RISK
   ↓
ALLOW

MEDIUM RISK
   ↓
TRIGGER 2FA

HIGH RISK
   ↓
BLOCK
```

This allows the system to balance fraud prevention with customer friction.

---

# 23. Model and Threshold Separation

An important design decision is that the model produces a probability while the routing layer decides what action to take.

```text
Random Forest
      ↓
Fraud Probability
      ↓
Risk Score
      ↓
Routing Thresholds
      ↓
ALLOW / 2FA / BLOCK
```

This separation makes it possible to change business policies without retraining the machine learning model.

For example, the organization could later change:

```text
ALLOW < 5%
2FA 5–10%
BLOCK >= 10%
```

to another policy while keeping the trained model unchanged.

---

# 24. Reproducibility

The project uses:

```text
random_state = 42
```

for reproducibility.

The trained model stores:

* Model
* Feature column names
* Random state
* Training boundary
* Validation boundary

This helps ensure that prediction-time preprocessing remains consistent with training-time preprocessing.

---

# 25. Important Data Science Principle

The final test set is treated as a **held-out dataset**.

Feature selection and threshold selection were performed using training and validation data.

The final test set was only used after those decisions were frozen.

Therefore:

```text
Training
    ↓
Feature development
    ↓
Validation
    ↓
Feature/threshold selection
    ↓
Freeze
    ↓
Final test evaluation
```

This reduces the risk of unintentionally overfitting decisions to the test set.

---

# 26. Limitations

This project uses the BankSim synthetic dataset, so its performance should not be interpreted as real-world banking performance.

The model also does not currently include:

* Real-time transaction history
* Customer behavioral profiles
* Device fingerprinting
* IP reputation
* Geolocation intelligence
* Merchant reputation services
* Graph-based fraud detection
* Model monitoring
* Concept drift detection
* Online learning
* Production authentication
* Database persistence

These would be potential future improvements.

---

# 27. Future Improvements

Potential next steps include:

### Model improvements

* Hyperparameter tuning
* Gradient boosting models
* XGBoost / LightGBM comparison
* Probability calibration
* Ensemble models
* Cost-sensitive optimization

### Feature improvements

* Customer transaction velocity
* Merchant transaction velocity
* Historical customer behavior
* Rolling transaction statistics
* Time-of-day features
* Customer-merchant interaction features
* Network/graph-based features

### Production improvements

* Database integration
* Authentication
* Logging
* Monitoring dashboard
* Model drift detection
* API rate limiting
* Docker deployment
* Cloud deployment

### Risk management improvements

* Cost-based threshold optimization
* Dynamic thresholds
* Merchant-specific thresholds
* Customer-specific risk profiles
* Explainable risk decisions
* Human review queue for high-risk transactions

---

# 28. Technology Stack

| Technology   | Purpose                      |
| ------------ | ---------------------------- |
| Python       | Machine learning and backend |
| Pandas       | Data processing              |
| NumPy        | Numerical computation        |
| Scikit-learn | Random Forest and evaluation |
| Joblib       | Model serialization          |
| FastAPI      | REST API                     |
| Uvicorn      | ASGI server                  |
| HTML         | Frontend structure           |
| CSS          | Frontend styling             |
| JavaScript   | Frontend/API integration     |
| Mermaid      | Architecture diagrams        |
| Git          | Version control              |
| GitHub       | Source code hosting          |

---

# 29. End-to-End System

```mermaid
flowchart LR

    A[BankSim Dataset]

    A --> B[Preprocessing]

    B --> C[Feature Engineering]

    C --> D[Chronological Split]

    D --> E[Training]
    D --> F[Validation]
    D --> G[Test]

    E --> H[Random Forest]

    H --> I[Fraud Probability]

    F --> J[Threshold Selection]

    I --> K[Risk Score]

    J --> L[5% / 10% Routing]

    K --> L

    L --> M[ALLOW]
    L --> N[TRIGGER 2FA]
    L --> O[BLOCK]

    P[Web Frontend] --> Q[FastAPI]

    Q --> B
    Q --> H

    M --> Q
    N --> Q
    O --> Q

    Q --> P
```

---

# 30. Repository

GitHub repository:

**Indian-Fraud-Detection**

The repository contains the complete machine learning pipeline, API, frontend, evaluation scripts, testing utilities, and project documentation.

---

# 31. Summary

The **AI Risk Manager** is an end-to-end transaction fraud detection and risk-routing system.

The project:

1. Loads and cleans BankSim transaction data.
2. Creates transaction-time features.
3. Splits data chronologically.
4. Performs feature ablation.
5. Trains a class-balanced Random Forest.
6. Evaluates the model using PR-AUC and ROC-AUC.
7. Selects routing thresholds using validation data.
8. Evaluates the frozen system on a chronological held-out test set.
9. Converts fraud probabilities into risk scores.
10. Routes transactions into ALLOW, TRIGGER_2FA, or BLOCK.
11. Exposes the model through a FastAPI `/predict` endpoint.
12. Provides a web frontend for interactive transaction risk assessment.

The final held-out test evaluation achieved:

```text
PR-AUC                 : 0.7810
ROC-AUC                : 0.9914

Fraud capture rate     : 96.46%
Fraud escape rate      : 0.73%

Overall approval rate  : 91.17%
2FA challenge rate     : 1.59%
Block rate             : 7.24%
```

The project demonstrates how a machine learning fraud classifier can be transformed into an operational transaction risk management system rather than functioning as a standalone classification model.

```
