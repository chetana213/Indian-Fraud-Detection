import pandas as pd
import numpy as np


DATA_PATH = "data/banksim_transactions.csv"


def load_data():
    """
    Load and clean the BankSim transaction dataset.
    """

    print(f"Loading dataset from: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    # ---------------------------------------------------------
    # Remove quotes that are present in some BankSim fields
    # ---------------------------------------------------------

    object_columns = df.select_dtypes(include=["object", "str"]).columns

    for column in object_columns:
        df[column] = (
            df[column]
            .astype(str)
            .str.strip()
            .str.strip("'")
            .str.strip('"')
        )

    # ---------------------------------------------------------
    # Convert age to categorical representation
    # ---------------------------------------------------------

    df["age"] = df["age"].replace("U", "Unknown")

    # ---------------------------------------------------------
    # Convert gender unknown values
    # ---------------------------------------------------------

    df["gender"] = df["gender"].replace(
        {
            "E": "Unknown",
            "U": "Unknown"
        }
    )

    # ---------------------------------------------------------
    # Remove useless location columns
    # ---------------------------------------------------------

    df = df.drop(
        columns=[
            "zipcodeOri",
            "zipMerchant"
        ]
    )

    # ---------------------------------------------------------
    # Basic validation
    # ---------------------------------------------------------

    if df["fraud"].isna().any():
        raise ValueError("Target column contains missing values.")

    if not set(df["fraud"].unique()).issubset({0, 1}):
        raise ValueError(
            "Target column must contain only 0 and 1."
        )

    # ---------------------------------------------------------
    # Sort chronologically
    # ---------------------------------------------------------

    df = df.sort_values("step").reset_index(drop=True)

    print("\nCleaned dataset:")
    print(f"Rows    : {len(df):,}")
    print(f"Columns : {len(df.columns)}")

    print("\nColumns:")
    for column in df.columns:
        print(f"  - {column}")

    print("\nTarget distribution:")
    print(df["fraud"].value_counts())

    print("\nTarget percentage:")
    print(
        (df["fraud"].value_counts(normalize=True) * 100)
        .round(3)
    )

    return df


def create_basic_features(df):
    """
    Create features that are available at transaction time.

    No target-derived features are created here.
    """

    df = df.copy()

    # ---------------------------------------------------------
    # Amount transformations
    # ---------------------------------------------------------

    df["amount_log"] = np.log1p(df["amount"])

    # ---------------------------------------------------------
    # Step-based temporal features
    # ---------------------------------------------------------

    df["step_sin"] = np.sin(
        2 * np.pi * df["step"] / 180
    )

    df["step_cos"] = np.cos(
        2 * np.pi * df["step"] / 180
    )

    return df


def prepare_features(df):
    """
    Prepare model-ready features.

    Customer and merchant IDs are deliberately NOT used
    directly because they can cause memorization.
    """

    df = create_basic_features(df)

    # ---------------------------------------------------------
    # Target
    # ---------------------------------------------------------

    y = df["fraud"].astype(int)

    # ---------------------------------------------------------
    # Features
    # ---------------------------------------------------------

    feature_columns = [
        "step",
        "amount",
        "amount_log",
        "step_sin",
        "step_cos",
        "age",
        "gender",
        "category"
    ]

    X = df[feature_columns].copy()

    # ---------------------------------------------------------
    # One-hot encode categorical features
    # ---------------------------------------------------------

    X = pd.get_dummies(
        X,
        columns=[
            "age",
            "gender",
            "category"
        ],
        dtype=int
    )

    print(
        f"\nPrepared feature matrix: "
        f"{X.shape[0]:,} rows × {X.shape[1]} features"
    )

    return X, y


if __name__ == "__main__":

    print("=" * 70)
    print("BANKSIM - PREPROCESSING TEST")
    print("=" * 70)

    df = load_data()

    X, y = prepare_features(df)

    print("\n================ FEATURE PREVIEW ================")

    print(X.head().to_string(index=False))

    print("\n================ FINAL CHECK ================")

    print(f"X shape : {X.shape}")
    print(f"y shape : {y.shape}")

    print("\nMissing values in X:")
    print(X.isna().sum().sum())

    print("\nMissing values in y:")
    print(y.isna().sum())

    print("\nPreprocessing completed successfully.")