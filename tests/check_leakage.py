import pandas as pd
import numpy as np

print("=" * 80)
print("AI RISK MANAGER - TARGET LEAKAGE / SEPARABILITY CHECK")
print("=" * 80)

DATASET = "data/creditcard.csv"

df = pd.read_csv(DATASET)

print("\n================ BASIC INFORMATION ================\n")

print("Rows:", len(df))
print("Columns:", len(df.columns))

print("\nTarget distribution:")
print(df["is_fraudulent"].value_counts(dropna=False))

# Remove rows without target
df = df.dropna(subset=["is_fraudulent"]).copy()

df["is_fraudulent"] = df["is_fraudulent"].astype(int)

print("\nRows with valid target:", len(df))

# ---------------------------------------------------------
# 1. Check whether any column directly matches the target
# ---------------------------------------------------------

print("\n================ DIRECT LEAKAGE CHECK ================\n")

for col in df.columns:

    if col == "is_fraudulent":
        continue

    try:

        numeric_col = pd.to_numeric(
            df[col],
            errors="coerce"
        )

        valid = numeric_col.notna()

        if valid.sum() == 0:
            continue

        target = df.loc[valid, "is_fraudulent"]

        # Check whether feature itself is exactly target
        matches = (
            numeric_col[valid].astype(int)
            == target
        ).mean()

        if matches > 0.90:

            print(
                f"WARNING: {col} matches target "
                f"{matches * 100:.2f}% of the time"
            )

    except Exception:
        pass


# ---------------------------------------------------------
# 2. Numeric feature separation
# ---------------------------------------------------------

print("\n================ NUMERIC FEATURE ANALYSIS ================\n")

numeric_columns = df.select_dtypes(
    include=np.number
).columns.tolist()

numeric_columns.remove("is_fraudulent")

for col in numeric_columns:

    legitimate = df.loc[
        df["is_fraudulent"] == 0,
        col
    ].dropna()

    fraud = df.loc[
        df["is_fraudulent"] == 1,
        col
    ].dropna()

    if len(legitimate) == 0 or len(fraud) == 0:
        continue

    print(f"\n--- {col} ---")

    print(
        f"Legitimate: "
        f"min={legitimate.min():.4f}, "
        f"median={legitimate.median():.4f}, "
        f"max={legitimate.max():.4f}"
    )

    print(
        f"Fraudulent: "
        f"min={fraud.min():.4f}, "
        f"median={fraud.median():.4f}, "
        f"max={fraud.max():.4f}"
    )

    # Check whether ranges overlap
    legitimate_min = legitimate.min()
    legitimate_max = legitimate.max()

    fraud_min = fraud.min()
    fraud_max = fraud.max()

    overlap_min = max(
        legitimate_min,
        fraud_min
    )

    overlap_max = min(
        legitimate_max,
        fraud_max
    )

    if overlap_min > overlap_max:

        print(
            "!!! NO RANGE OVERLAP - "
            "THIS FEATURE PERFECTLY SEPARATES THE CLASSES !!!"
        )


# ---------------------------------------------------------
# 3. Categorical fraud rates
# ---------------------------------------------------------

print("\n================ CATEGORICAL SEPARATION ================\n")

categorical_columns = [
    "location",
    "card_type",
    "purchase_category",
    "fraud_type"
]

for col in categorical_columns:

    if col not in df.columns:
        continue

    print(f"\n--- {col} ---")

    result = (
        df.groupby(col, dropna=False)["is_fraudulent"]
        .agg(
            count="count",
            fraud_rate="mean"
        )
        .sort_values(
            "fraud_rate",
            ascending=False
        )
    )

    result["fraud_rate"] *= 100

    print(result.to_string())


# ---------------------------------------------------------
# 4. Missing-value patterns
# ---------------------------------------------------------

print("\n================ MISSING VALUE ANALYSIS ================\n")

for col in df.columns:

    if col == "is_fraudulent":
        continue

    missing = df[col].isna()

    if missing.sum() == 0:
        continue

    fraud_rate_missing = (
        df.loc[missing, "is_fraudulent"].mean()
    )

    fraud_rate_present = (
        df.loc[~missing, "is_fraudulent"].mean()
    )

    print(
        f"{col}: "
        f"missing={missing.sum()} | "
        f"fraud if missing="
        f"{fraud_rate_missing * 100:.2f}% | "
        f"fraud if present="
        f"{fraud_rate_present * 100:.2f}%"
    )


# ---------------------------------------------------------
# 5. Transaction time relationship
# ---------------------------------------------------------

print("\n================ TIME ANALYSIS ================\n")

if "transaction_time" in df.columns:

    time = pd.to_datetime(
        df["transaction_time"],
        errors="coerce"
    )

    df["tmp_hour"] = time.dt.hour
    df["tmp_day"] = time.dt.day
    df["tmp_month"] = time.dt.month
    df["tmp_dow"] = time.dt.dayofweek

    for col in [
        "tmp_hour",
        "tmp_day",
        "tmp_month",
        "tmp_dow"
    ]:

        result = (
            df.groupby(col, dropna=False)["is_fraudulent"]
            .mean()
            * 100
        )

        print(f"\n{col}:")
        print(result.round(2).to_string())


# ---------------------------------------------------------
# 6. Fraud type check
# ---------------------------------------------------------

if "fraud_type" in df.columns:

    print(
        "\n================ FRAUD TYPE CHECK ================\n"
    )

    print(
        pd.crosstab(
            df["fraud_type"].fillna("MISSING"),
            df["is_fraudulent"],
            margins=True
        )
    )


print("\n" + "=" * 80)
print("LEAKAGE CHECK COMPLETED")
print("=" * 80)