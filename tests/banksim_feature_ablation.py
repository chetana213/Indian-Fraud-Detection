import os
import sys
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score
)

# ---------------------------------------------------------
# Allow importing from src/
# ---------------------------------------------------------
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(ROOT_DIR, "src")

if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from preprocess_banksim import load_data, prepare_features


# =========================================================
# CONFIGURATION
# =========================================================

RANDOM_STATE = 42

# Chronological split
TRAIN_END = 132
VALIDATION_END = 156


# =========================================================
# FEATURE GROUP DETECTION
# =========================================================

def get_feature_groups(X):

    features = list(X.columns)

    amount_features = [
        f for f in features
        if f in ["amount", "amount_log"]
    ]

    temporal_features = [
        f for f in features
        if f in ["step", "step_sin", "step_cos"]
    ]

    category_features = [
        f for f in features
        if f.startswith("category_")
    ]

    demographic_features = [
        f for f in features
        if (
            f.startswith("age_")
            or f.startswith("gender_")
        )
    ]

    return (
        amount_features,
        category_features,
        demographic_features,
        temporal_features
    )


# =========================================================
# MODEL EVALUATION
# =========================================================

def evaluate_model(
    name,
    X_train,
    y_train,
    X_val,
    y_val
):

    print("\n" + "=" * 80)
    print(f"MODEL: {name}")
    print("=" * 80)

    print("Training...")
    print(f"Features        : {X_train.shape[1]}")
    
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_val)[:, 1]

    predictions = (
        probabilities >= 0.50
    ).astype(int)

    pr_auc = average_precision_score(
        y_val,
        probabilities
    )

    roc_auc = roc_auc_score(
        y_val,
        probabilities
    )

    precision = precision_score(
        y_val,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_val,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_val,
        predictions,
        zero_division=0
    )

    print(f"PR-AUC          : {pr_auc:.4f}")
    print(f"ROC-AUC         : {roc_auc:.4f}")
    print(f"Fraud Precision : {precision:.4f}")
    print(f"Fraud Recall    : {recall:.4f}")
    print(f"Fraud F1        : {f1:.4f}")

    return {
        "model": name,
        "features": X_train.shape[1],
        "pr_auc": round(pr_auc, 4),
        "roc_auc": round(roc_auc, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4)
    }


# =========================================================
# MAIN
# =========================================================

def main():

    print("=" * 80)
    print("BANKSIM - FINAL FEATURE ABLATION STUDY")
    print("=" * 80)

    # -----------------------------------------------------
    # Load dataset
    # -----------------------------------------------------

    print("\nLoading dataset...")

    df = load_data()

    # -----------------------------------------------------
    # Chronological split
    # -----------------------------------------------------

    train_df = df[df["step"] < TRAIN_END].copy()

    validation_df = df[
        (df["step"] >= TRAIN_END) &
        (df["step"] < VALIDATION_END)
    ].copy()

    test_df = df[
        df["step"] >= VALIDATION_END
    ].copy()

    print("\n" + "=" * 80)
    print("CHRONOLOGICAL SPLIT")
    print("=" * 80)

    print(
        f"Training steps   : 0 -> {TRAIN_END - 1}"
    )

    print(
        f"Validation steps : {TRAIN_END} -> {VALIDATION_END - 1}"
    )

    print(
        f"Test steps       : {VALIDATION_END} -> {df['step'].max()}"
    )

    print("\nDataset sizes:")
    print(f"Training   : {len(train_df):,}")
    print(f"Validation : {len(validation_df):,}")
    print(f"Test       : {len(test_df):,}")

    # -----------------------------------------------------
    # Prepare features
    # -----------------------------------------------------

    print("\nPreparing features...")

    X_train, y_train = prepare_features(train_df)
    X_val, y_val = prepare_features(validation_df)
    X_test, y_test = prepare_features(test_df)

    # Make sure every split has exactly the same columns
    X_val = X_val.reindex(
        columns=X_train.columns,
        fill_value=0
    )

    X_test = X_test.reindex(
        columns=X_train.columns,
        fill_value=0
    )

    print(
        f"\nTotal available features: "
        f"{X_train.shape[1]}"
    )

    # -----------------------------------------------------
    # Identify feature groups
    # -----------------------------------------------------

    (
        amount_features,
        category_features,
        demographic_features,
        temporal_features
    ) = get_feature_groups(X_train)

    print("\n" + "=" * 80)
    print("FEATURE GROUPS")
    print("=" * 80)

    print(
        f"Amount features      : "
        f"{len(amount_features)}"
    )

    print(
        f"Category features    : "
        f"{len(category_features)}"
    )

    print(
        f"Demographic features : "
        f"{len(demographic_features)}"
    )

    print(
        f"Temporal features    : "
        f"{len(temporal_features)}"
    )

    print("\nAmount:")
    print(amount_features)

    print("\nTemporal:")
    print(temporal_features)

    # -----------------------------------------------------
    # Define experiments
    # -----------------------------------------------------

    all_features = list(X_train.columns)

    experiments = {}

    # 1. Baseline
    experiments[
        "ALL FEATURES"
    ] = all_features

    # 2. Remove amount_log only
    experiments[
        "ALL - AMOUNT_LOG"
    ] = [
        f for f in all_features
        if f != "amount_log"
    ]

    # 3. Remove temporal transformations
    experiments[
        "ALL - STEP_SIN/COS"
    ] = [
        f for f in all_features
        if f not in ["step_sin", "step_cos"]
    ]

    # 4. Remove all amount features
    experiments[
        "ALL - AMOUNT FEATURES"
    ] = [
        f for f in all_features
        if f not in amount_features
    ]

    # 5. Remove category
    experiments[
        "ALL - CATEGORY"
    ] = [
        f for f in all_features
        if f not in category_features
    ]

    # 6. Amount + Category
    experiments[
        "AMOUNT + CATEGORY"
    ] = (
        amount_features +
        category_features
    )

    # 7. Original non-ID features
    experiments[
        "ORIGINAL FEATURES ONLY"
    ] = [
        f for f in all_features
        if f not in [
            "amount_log",
            "step_sin",
            "step_cos"
        ]
    ]

    # -----------------------------------------------------
    # Run experiments
    # -----------------------------------------------------

    results = []

    for name, features in experiments.items():

        result = evaluate_model(
            name,
            X_train[features],
            y_train,
            X_val[features],
            y_val
        )

        results.append(result)

    # -----------------------------------------------------
    # Summary
    # -----------------------------------------------------

    results_df = pd.DataFrame(results)

    print("\n\n" + "=" * 100)
    print("FINAL FEATURE ABLATION SUMMARY")
    print("=" * 100)

    print(
        results_df.to_string(index=False)
    )

    # -----------------------------------------------------
    # Rank by PR-AUC
    # -----------------------------------------------------

    ranked = results_df.sort_values(
        "pr_auc",
        ascending=False
    )

    print("\n" + "=" * 100)
    print("RANKING BY PR-AUC")
    print("=" * 100)

    print(
        ranked.to_string(index=False)
    )

    # -----------------------------------------------------
    # Save results
    # -----------------------------------------------------

    output_path = os.path.join(
        ROOT_DIR,
        "artifacts",
        "banksim_feature_ablation_v2.csv"
    )

    os.makedirs(
        os.path.dirname(output_path),
        exist_ok=True
    )

    results_df.to_csv(
        output_path,
        index=False
    )

    print(
        f"\nResults saved to: {output_path}"
    )

    print("\n" + "=" * 80)
    print("FEATURE ABLATION COMPLETED")
    print("=" * 80)

    print(
        "\nIMPORTANT:"
        "\nNo test-set results were used to select features."
        "\nFeature selection was performed using training + validation only."
    )


if __name__ == "__main__":
    main()