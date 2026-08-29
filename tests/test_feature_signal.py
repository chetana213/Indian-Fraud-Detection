import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score


print("=" * 80)
print("AI RISK MANAGER - FEATURE SIGNAL SANITY CHECK")
print("=" * 80)

DATASET = "data/creditcard.csv"

df = pd.read_csv(DATASET)

# ---------------------------------------------------------
# Remove rows without target
# ---------------------------------------------------------

df = df.dropna(
    subset=["is_fraudulent"]
).copy()

df["is_fraudulent"] = df["is_fraudulent"].astype(int)

# ---------------------------------------------------------
# Convert timestamp
# ---------------------------------------------------------

df["transaction_time"] = pd.to_datetime(
    df["transaction_time"],
    errors="coerce"
)

df["hour"] = (
    df["transaction_time"]
    .dt.hour
)

df["day_of_week"] = (
    df["transaction_time"]
    .dt.dayofweek
)

df["month"] = (
    df["transaction_time"]
    .dt.month
)

df["day"] = (
    df["transaction_time"]
    .dt.day
)

df["is_weekend"] = (
    df["day_of_week"] >= 5
).astype(int)

df["is_night"] = (
    (df["hour"] < 6) |
    (df["hour"] >= 22)
).astype(int)

# ---------------------------------------------------------
# IMPORTANT:
# Do NOT use IDs or target-derived columns.
# ---------------------------------------------------------

features = [
    "amount",
    "customer_age",
    "hour",
    "day_of_week",
    "month",
    "day",
    "is_weekend",
    "is_night",
    "location",
    "card_type",
    "purchase_category"
]

X = df[features]
y = df["is_fraudulent"]

numeric_features = [
    "amount",
    "customer_age",
    "hour",
    "day_of_week",
    "month",
    "day",
    "is_weekend",
    "is_night"
]

categorical_features = [
    "location",
    "card_type",
    "purchase_category"
]

# ---------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------

numeric_pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="median")
    )
])

categorical_pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="most_frequent")
    ),
    (
        "encoder",
        OneHotEncoder(
            handle_unknown="ignore"
        )
    )
])

preprocessor = ColumnTransformer([
    (
        "numeric",
        numeric_pipeline,
        numeric_features
    ),
    (
        "categorical",
        categorical_pipeline,
        categorical_features
    )
])

# ---------------------------------------------------------
# Simple Random Forest
# ---------------------------------------------------------

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=8,
    min_samples_leaf=5,
    random_state=42,
    n_jobs=-1
)

pipeline = Pipeline([
    (
        "preprocessor",
        preprocessor
    ),
    (
        "model",
        model
    )
])

# ---------------------------------------------------------
# Train/test split
# ---------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

print("\nDataset:")
print("Total samples :", len(df))
print("Training      :", len(X_train))
print("Testing       :", len(X_test))

print("\nTraining simple feature-only Random Forest...")

pipeline.fit(
    X_train,
    y_train
)

# ---------------------------------------------------------
# Predictions
# ---------------------------------------------------------

predictions = pipeline.predict(X_test)

probabilities = pipeline.predict_proba(
    X_test
)[:, 1]

# ---------------------------------------------------------
# Results
# ---------------------------------------------------------

print("\n" + "=" * 80)
print("FEATURE-ONLY MODEL RESULTS")
print("=" * 80)

print(
    classification_report(
        y_test,
        predictions,
        digits=4
    )
)

print(
    f"ROC-AUC: {roc_auc_score(y_test, probabilities):.4f}"
)

print("\n" + "=" * 80)
print("INTERPRETATION")
print("=" * 80)

accuracy = (
    predictions == y_test
).mean()

if accuracy >= 0.99:

    print(
        "WARNING: Feature-only model is also near-perfect."
    )

    print(
        "This strongly suggests that the dataset contains"
    )

    print(
        "a very strong synthetic/predictable relationship"
    )

    print(
        "between the available transaction features and fraud."
    )

elif accuracy >= 0.90:

    print(
        "The features contain strong predictive signal."
    )

    print(
        "The dataset may be relatively easy compared with"
    )

    print(
        "a real-world fraud detection problem."
    )

else:

    print(
        "The feature-only model does not achieve near-perfect"
    )

    print(
        "performance. Investigate the original training setup."
    )

print("\nFeature-only sanity check completed.")