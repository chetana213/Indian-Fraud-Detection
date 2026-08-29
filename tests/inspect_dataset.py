import pandas as pd

DATASET = "data/creditcard.csv"

print("=" * 80)
print("AI RISK MANAGER - DATASET INSPECTION")
print("=" * 80)

df = pd.read_csv(DATASET)

print("\n================ DATASET SHAPE ================")
print(f"Rows    : {len(df)}")
print(f"Columns : {len(df.columns)}")

print("\n================ COLUMNS ================")
for col in df.columns:
    print(f"- {col}")

print("\n================ TARGET DISTRIBUTION ================")

if "is_fraudulent" in df.columns:
    print(df["is_fraudulent"].value_counts())
    print("\nFraud percentage:")
    print(
        f"{df['is_fraudulent'].mean() * 100:.2f}%"
    )

print("\n================ NUMERIC FEATURES ================")

numeric_cols = df.select_dtypes(include="number").columns

print(
    df[numeric_cols].describe().T[
        ["count", "mean", "std", "min", "50%", "max"]
    ].to_string()
)

print("\n================ FRAUD VS LEGITIMATE ================")

if "is_fraudulent" in df.columns:

    grouped = df.groupby("is_fraudulent")

    for col in [
        "amount",
        "customer_age",
        "hour"
    ]:
        if col in df.columns:
            print(f"\n{col}")

            print(
                grouped[col]
                .agg(["mean", "median", "min", "max"])
                .to_string()
            )

print("\n================ CATEGORICAL FEATURES ================")

for col in [
    "location",
    "card_type",
    "purchase_category"
]:

    if col in df.columns:

        print(f"\n{col}")

        print(
            df[col]
            .value_counts()
            .head(15)
            .to_string()
        )

print("\n================ FRAUD RATE BY CATEGORY ================")

for col in [
    "location",
    "card_type",
    "purchase_category"
]:

    if col in df.columns and "is_fraudulent" in df.columns:

        print(f"\n{col}")

        result = (
            df.groupby(col)["is_fraudulent"]
            .agg(["count", "mean"])
            .sort_values("mean", ascending=False)
        )

        result["fraud_rate_%"] = result["mean"] * 100

        print(
            result[
                ["count", "fraud_rate_%"]
            ].head(15).to_string()
        )

print("\n" + "=" * 80)
print("DATASET INSPECTION COMPLETED")
print("=" * 80)