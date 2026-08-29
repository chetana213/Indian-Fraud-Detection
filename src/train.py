import os
import sys
import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    average_precision_score,
    roc_auc_score
)

# =========================================================
# PATH CONFIGURATION
# =========================================================

ROOT_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

SRC_DIR = os.path.join(ROOT_DIR, "src")

if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from preprocess_banksim import load_data, prepare_features


# =========================================================
# CONFIGURATION
# =========================================================

RANDOM_STATE = 42

# Chronological boundaries
TRAIN_END = 132
VALIDATION_END = 156

MODEL_PATH = os.path.join(
    ROOT_DIR,
    "artifacts",
    "banksim_fraud_model.joblib"
)

SPLITS_PATH = os.path.join(
    ROOT_DIR,
    "artifacts",
    "banksim_data_splits.joblib"
)


# =========================================================
# MAIN
# =========================================================

def main():

    print("=" * 70)
    print("BANKSIM - FINAL RANDOM FOREST TRAINING")
    print("=" * 70)

    # -----------------------------------------------------
    # Load dataset
    # -----------------------------------------------------

    print("\nLoading and cleaning dataset...")

    df = load_data()

    # -----------------------------------------------------
    # Chronological split
    # -----------------------------------------------------

    train_df = df[
        df["step"] < TRAIN_END
    ].copy()

    validation_df = df[
        (df["step"] >= TRAIN_END) &
        (df["step"] < VALIDATION_END)
    ].copy()

    test_df = df[
        df["step"] >= VALIDATION_END
    ].copy()

    print("\n" + "=" * 70)
    print("CHRONOLOGICAL SPLIT")
    print("=" * 70)

    print(
        f"Training period   : "
        f"0 -> {TRAIN_END - 1}"
    )

    print(
        f"Validation period : "
        f"{TRAIN_END} -> {VALIDATION_END - 1}"
    )

    print(
        f"Test period       : "
        f"{VALIDATION_END} -> {df['step'].max()}"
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

    # -----------------------------------------------------
    # Ensure identical feature columns
    # -----------------------------------------------------

    X_val = X_val.reindex(
        columns=X_train.columns,
        fill_value=0
    )

    X_test = X_test.reindex(
        columns=X_train.columns,
        fill_value=0
    )

    print("\n" + "=" * 70)
    print("FINAL FEATURE SET")
    print("=" * 70)

    print(
        f"Features : {X_train.shape[1]}"
    )

    print(
        "\nUsing the feature set selected by the "
        "BankSim feature ablation study."
    )

    print("\nFeatures:")

    for i, feature in enumerate(
        X_train.columns,
        start=1
    ):
        print(
            f"{i:2d}. {feature}"
        )

    # -----------------------------------------------------
    # Target distribution
    # -----------------------------------------------------

    print("\n" + "=" * 70)
    print("TARGET DISTRIBUTION")
    print("=" * 70)

    print("\nTraining:")
    print(y_train.value_counts())
    print(
        (y_train.value_counts(normalize=True) * 100)
        .round(3)
    )

    print("\nValidation:")
    print(y_val.value_counts())
    print(
        (y_val.value_counts(normalize=True) * 100)
        .round(3)
    )

    print("\nTest:")
    print(y_test.value_counts())
    print(
        (y_test.value_counts(normalize=True) * 100)
        .round(3)
    )

    # -----------------------------------------------------
    # Create Random Forest
    # -----------------------------------------------------

    print("\n" + "=" * 70)
    print("CREATING FINAL RANDOM FOREST")
    print("=" * 70)

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    print("\nTraining model...")

    model.fit(
        X_train,
        y_train
    )

    print("Training completed.")

    # -----------------------------------------------------
    # Validation evaluation
    # -----------------------------------------------------

    print("\n" + "=" * 70)
    print("VALIDATION RESULTS")
    print("=" * 70)

    val_probabilities = model.predict_proba(
        X_val
    )[:, 1]

    val_predictions = (
        val_probabilities >= 0.50
    ).astype(int)

    print(
        classification_report(
            y_val,
            val_predictions,
            digits=4,
            zero_division=0
        )
    )

    val_pr_auc = average_precision_score(
        y_val,
        val_probabilities
    )

    val_roc_auc = roc_auc_score(
        y_val,
        val_probabilities
    )

    print(
        f"Validation PR-AUC  : "
        f"{val_pr_auc:.4f}"
    )

    print(
        f"Validation ROC-AUC : "
        f"{val_roc_auc:.4f}"
    )

    # -----------------------------------------------------
    # Feature importance
    # -----------------------------------------------------

    importance_df = pd.DataFrame({
        "feature": X_train.columns,
        "importance": model.feature_importances_
    })

    importance_df = importance_df.sort_values(
        "importance",
        ascending=False
    )

    print("\n" + "=" * 70)
    print("TOP 15 FEATURES")
    print("=" * 70)

    print(
        importance_df.head(15)
        .to_string(index=False)
    )

    # -----------------------------------------------------
    # Save model
    # -----------------------------------------------------

    os.makedirs(
        os.path.dirname(MODEL_PATH),
        exist_ok=True
    )

    joblib.dump(
        {
            "model": model,
            "feature_columns": list(
                X_train.columns
            ),
            "random_state": RANDOM_STATE,
            "train_end": TRAIN_END,
            "validation_end": VALIDATION_END
        },
        MODEL_PATH
    )

    print(
        f"\nModel saved to: {MODEL_PATH}"
    )

    # -----------------------------------------------------
    # Save splits
    # -----------------------------------------------------

    joblib.dump(
        {
            "X_train": X_train,
            "y_train": y_train,
            "X_validation": X_val,
            "y_validation": y_val,
            "X_test": X_test,
            "y_test": y_test,
            "feature_columns": list(
                X_train.columns
            ),
            "train_end": TRAIN_END,
            "validation_end": VALIDATION_END
        },
        SPLITS_PATH
    )

    print(
        f"Data splits saved to: {SPLITS_PATH}"
    )

    # -----------------------------------------------------
    # Final information
    # -----------------------------------------------------

    print("\n" + "=" * 70)
    print("FINAL TRAINING COMPLETED")
    print("=" * 70)

    print(
        "\nThe model has been trained using:"
    )

    print(
        "- Chronological training data"
    )

    print(
        "- 31 frozen features"
    )

    print(
        "- class_weight='balanced'"
    )

    print(
        "- 300 Random Forest trees"
    )

    print(
        "\nThe test set has NOT been used for "
        "model or threshold selection."
    )


if __name__ == "__main__":
    main()