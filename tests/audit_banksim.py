import pandas as pd
import numpy as np

FILE = "data/banksim_transactions.csv"


def section(title):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


print("=" * 80)
print("BANKSIM DATASET - COMPLETE DATA QUALITY & LEAKAGE AUDIT")
print("=" * 80)

# ============================================================
# 1. LOAD DATASET
# ============================================================

print("\nLoading dataset...")

df = pd.read_csv(FILE)

print(f"Rows    : {len(df):,}")
print(f"Columns : {len(df.columns)}")

# ============================================================
# 2. COLUMN INFORMATION
# ============================================================

section("COLUMN INFORMATION")

print("\nColumns:")

for i, col in enumerate(df.columns, 1):
    print(f"{i:2}. {col}")

print("\nData types:")
print(df.dtypes)

# ============================================================
# 3. FIRST / LAST ROWS
# ============================================================

section("SAMPLE DATA")

print("\nFirst 10 rows:")
print(df.head(10).to_string(index=False))

print("\nLast 10 rows:")
print(df.tail(10).to_string(index=False))

# ============================================================
# 4. TARGET ANALYSIS
# ============================================================

section("TARGET ANALYSIS")

print("\nTarget column: fraud")

print("\nTarget values:")
print(df["fraud"].value_counts(dropna=False))

print("\nTarget percentages:")
print(
    (df["fraud"].value_counts(normalize=True, dropna=False) * 100)
    .round(3)
)

fraud_count = (df["fraud"] == 1).sum()
legitimate_count = (df["fraud"] == 0).sum()

print(f"\nLegitimate transactions : {legitimate_count:,}")
print(f"Fraudulent transactions : {fraud_count:,}")
print(f"Fraud rate              : {fraud_count / len(df) * 100:.3f}%")

# ============================================================
# 5. MISSING VALUES
# ============================================================

section("MISSING VALUE ANALYSIS")

missing = pd.DataFrame({
    "missing_count": df.isna().sum(),
    "missing_percent": df.isna().mean() * 100
})

missing = missing.sort_values(
    "missing_count",
    ascending=False
)

print(missing.to_string())

# ============================================================
# 6. DUPLICATE ANALYSIS
# ============================================================

section("DUPLICATE ANALYSIS")

exact_duplicates = df.duplicated().sum()

print(f"Exact duplicate rows: {exact_duplicates:,}")

if exact_duplicates > 0:
    print("\nExample duplicate rows:")
    print(
        df[df.duplicated(keep=False)]
        .head(10)
        .to_string(index=False)
    )

# ============================================================
# 7. UNIQUE VALUE ANALYSIS
# ============================================================

section("UNIQUE VALUE ANALYSIS")

for col in df.columns:

    print(
        f"{col:15} "
        f"unique={df[col].nunique(dropna=True):,} "
        f"missing={df[col].isna().sum():,}"
    )

# ============================================================
# 8. CUSTOMER ANALYSIS
# ============================================================

section("CUSTOMER ANALYSIS")

print(
    f"\nUnique customers: "
    f"{df['customer'].nunique():,}"
)

customer_counts = df["customer"].value_counts()

print("\nTransactions per customer:")
print(customer_counts.describe())

print("\nCustomers with multiple transactions:")
print(
    (customer_counts > 1).sum()
)

# ============================================================
# 9. MERCHANT ANALYSIS
# ============================================================

section("MERCHANT ANALYSIS")

print(
    f"\nUnique merchants: "
    f"{df['merchant'].nunique():,}"
)

merchant_counts = df["merchant"].value_counts()

print("\nTransactions per merchant:")
print(merchant_counts.describe())

print("\nMerchants with multiple transactions:")
print(
    (merchant_counts > 1).sum()
)

# ============================================================
# 10. NUMERIC FEATURE ANALYSIS
# ============================================================

section("NUMERIC FEATURE ANALYSIS")

numeric_columns = [
    "step",
    "age",
    "amount"
]

for col in numeric_columns:

    print(f"\n--- {col} ---")

    print(
        df[col].describe()
    )

# ============================================================
# 11. CATEGORICAL FEATURE ANALYSIS
# ============================================================

section("CATEGORICAL FEATURE ANALYSIS")

categorical_columns = [
    "gender",
    "category",
    "zipcodeOri",
    "merchant",
    "zipMerchant"
]

for col in categorical_columns:

    print(f"\n--- {col} ---")

    print(
        f"Unique values: "
        f"{df[col].nunique(dropna=True):,}"
    )

    print("\nMost common values:")

    print(
        df[col]
        .value_counts(dropna=False)
        .head(15)
    )

# ============================================================
# 12. FRAUD BY CATEGORY
# ============================================================

section("FRAUD RATE BY CATEGORY")

category_stats = (
    df.groupby("category")["fraud"]
    .agg(
        transactions="count",
        fraud_count="sum",
        fraud_rate="mean"
    )
)

category_stats["fraud_rate_percent"] = (
    category_stats["fraud_rate"] * 100
)

category_stats = category_stats.sort_values(
    "fraud_rate",
    ascending=False
)

print(
    category_stats.to_string()
)

# ============================================================
# 13. FRAUD BY GENDER
# ============================================================

section("FRAUD RATE BY GENDER")

gender_stats = (
    df.groupby("gender")["fraud"]
    .agg(
        transactions="count",
        fraud_count="sum",
        fraud_rate="mean"
    )
)

gender_stats["fraud_rate_percent"] = (
    gender_stats["fraud_rate"] * 100
)

print(
    gender_stats.to_string()
)

# ============================================================
# 14. FRAUD BY AGE
# ============================================================

section("FRAUD RATE BY AGE")

age_stats = (
    df.groupby("age")["fraud"]
    .agg(
        transactions="count",
        fraud_count="sum",
        fraud_rate="mean"
    )
)

age_stats["fraud_rate_percent"] = (
    age_stats["fraud_rate"] * 100
)

print(
    age_stats.to_string()
)

# ============================================================
# 15. AMOUNT ANALYSIS
# ============================================================

section("TRANSACTION AMOUNT ANALYSIS")

print("\nAmount statistics by target:")

amount_stats = (
    df.groupby("fraud")["amount"]
    .agg(
        transactions="count",
        mean="mean",
        median="median",
        minimum="min",
        maximum="max"
    )
)

print(
    amount_stats.to_string()
)

# ============================================================
# 16. TIME / STEP ANALYSIS
# ============================================================

section("TEMPORAL ANALYSIS")

print(
    f"\nMinimum step : {df['step'].min()}"
)

print(
    f"Maximum step : {df['step'].max()}"
)

print(
    f"Unique steps : {df['step'].nunique():,}"
)

print("\nTransactions per step:")

step_counts = df["step"].value_counts().sort_index()

print(
    step_counts.describe()
)

# ============================================================
# 17. FRAUD RATE OVER TIME
# ============================================================

section("FRAUD RATE OVER TIME")

step_stats = (
    df.groupby("step")["fraud"]
    .agg(
        transactions="count",
        fraud_count="sum",
        fraud_rate="mean"
    )
)

step_stats["fraud_rate_percent"] = (
    step_stats["fraud_rate"] * 100
)

print("\nFirst 15 steps:")
print(
    step_stats.head(15).to_string()
)

print("\nLast 15 steps:")
print(
    step_stats.tail(15).to_string()
)

print(
    f"\nMinimum step fraud rate : "
    f"{step_stats['fraud_rate'].min() * 100:.3f}%"
)

print(
    f"Maximum step fraud rate : "
    f"{step_stats['fraud_rate'].max() * 100:.3f}%"
)

print(
    f"Average step fraud rate : "
    f"{step_stats['fraud_rate'].mean() * 100:.3f}%"
)

# ============================================================
# 18. CUSTOMER FRAUD BEHAVIOR
# ============================================================

section("CUSTOMER FRAUD BEHAVIOR")

customer_fraud = (
    df.groupby("customer")["fraud"]
    .agg(
        transactions="count",
        fraud_count="sum",
        fraud_rate="mean"
    )
)

customer_fraud["fraud_rate_percent"] = (
    customer_fraud["fraud_rate"] * 100
)

print("\nCustomers with highest transaction counts:")

print(
    customer_fraud
    .sort_values("transactions", ascending=False)
    .head(10)
    .to_string()
)

print("\nCustomers with highest fraud counts:")

print(
    customer_fraud
    .sort_values("fraud_count", ascending=False)
    .head(10)
    .to_string()
)

# ============================================================
# 19. MERCHANT FRAUD BEHAVIOR
# ============================================================

section("MERCHANT FRAUD BEHAVIOR")

merchant_fraud = (
    df.groupby("merchant")["fraud"]
    .agg(
        transactions="count",
        fraud_count="sum",
        fraud_rate="mean"
    )
)

merchant_fraud["fraud_rate_percent"] = (
    merchant_fraud["fraud_rate"] * 100
)

print("\nMerchants with highest transaction counts:")

print(
    merchant_fraud
    .sort_values("transactions", ascending=False)
    .head(15)
    .to_string()
)

print("\nMerchants with highest fraud rates:")

print(
    merchant_fraud
    .sort_values("fraud_rate", ascending=False)
    .head(15)
    .to_string()
)

# ============================================================
# 20. CUSTOMER + MERCHANT DUPLICATES
# ============================================================

section("TRANSACTION COMBINATION DUPLICATES")

combination_columns = [
    "customer",
    "merchant",
    "amount"
]

duplicates = df.duplicated(
    subset=combination_columns
).sum()

print(
    "Duplicate customer + merchant + amount combinations:",
    f"{duplicates:,}"
)

# ============================================================
# 21. CONFLICTING LABEL CHECK
# ============================================================

section("DUPLICATE TRANSACTION LABEL CONSISTENCY")

group_columns = [
    "customer",
    "merchant",
    "step",
    "amount"
]

label_consistency = (
    df.groupby(group_columns, dropna=False)["fraud"]
    .nunique()
)

conflicting = (
    label_consistency > 1
).sum()

print(
    "Transaction groups with conflicting fraud labels:",
    conflicting
)

# ============================================================
# 22. DIRECT LEAKAGE CHECK
# ============================================================

section("DIRECT TARGET LEAKAGE CHECK")

print(
    "\nChecking whether 'fraud' appears inside another column..."
)

for col in df.columns:

    if col == "fraud":
        continue

    try:

        correlation = df[col].corr(
            df["fraud"]
        )

        if pd.notna(correlation):

            print(
                f"{col:15} correlation={correlation:.4f}"
            )

    except Exception:
        pass

print(
    """
IMPORTANT:

Correlation alone does NOT prove leakage.

We will also investigate:
- post-transaction information
- customer/merchant memorization
- temporal leakage
- target-derived features
"""
)

# ============================================================
# 23. DATA RANGE SANITY
# ============================================================

section("DATA RANGE SANITY CHECK")

print("\nAge range:")
print(
    df["age"].value_counts().sort_index()
)

print("\nAmount range:")
print(
    df["amount"].describe()
)

print("\nGender values:")
print(
    df["gender"].value_counts(dropna=False)
)

print("\nCategory count:")
print(
    df["category"].nunique()
)

# ============================================================
# 24. FINAL COLUMN CLASSIFICATION
# ============================================================

section("PRELIMINARY FEATURE CLASSIFICATION")

print(
    """
TARGET
------
fraud

LIKELY PREDICTIVE FEATURES
--------------------------
step
age
gender
category
amount

IDENTIFIER / HIGH-CARDINALITY FEATURES
--------------------------------------
customer
merchant

LOCATION FEATURES
-----------------
zipcodeOri
zipMerchant

These will NOT automatically be included in the
model. We will decide after reviewing the audit.
"""
)

# ============================================================
# 25. FINAL SUMMARY
# ============================================================

section("AUDIT SUMMARY")

print(
    f"""
Dataset file      : {FILE}
Total rows        : {len(df):,}
Total columns     : {len(df.columns)}
Fraud rows        : {fraud_count:,}
Legitimate rows   : {legitimate_count:,}
Fraud percentage  : {fraud_count / len(df) * 100:.3f}%

Exact duplicates  : {exact_duplicates:,}

Unique customers  : {df['customer'].nunique():,}
Unique merchants  : {df['merchant'].nunique():,}

Time range        : {df['step'].min()} -> {df['step'].max()}
"""
)

print("=" * 80)
print("AUDIT COMPLETED")
print("=" * 80)

print("\nNO MODEL TRAINING WAS PERFORMED.")
print("Review this output before creating the ML pipeline.")