import os
import sys
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    classification_report,
    average_precision_score,
    roc_auc_score,
    confusion_matrix
)


# =========================================================
# PATH CONFIGURATION
# =========================================================

ROOT_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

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

RESULTS_PATH = os.path.join(
    ROOT_DIR,
    "artifacts",
    "banksim_evaluation_results.joblib"
)


# =========================================================
# BUSINESS REQUIREMENTS
# =========================================================

MIN_FRAUD_CAPTURE = 0.80

MAX_LEGITIMATE_BLOCK = 0.10

MIN_LEGITIMATE_APPROVAL = 0.50


# =========================================================
# ROUTING FUNCTION
# =========================================================

def route_transactions(
    probabilities,
    allow_threshold,
    block_threshold
):

    decisions = np.where(
        probabilities < allow_threshold,
        "ALLOW",
        np.where(
            probabilities < block_threshold,
            "TRIGGER_2FA",
            "BLOCK"
        )
    )

    return decisions


# =========================================================
# BUSINESS METRICS
# =========================================================

def calculate_routing_metrics(
    y_true,
    decisions
):

    y_true = np.asarray(y_true)
    decisions = np.asarray(decisions)

    fraud = y_true == 1
    legitimate = y_true == 0

    fraud_allowed = np.sum(
        fraud & (decisions == "ALLOW")
    )

    fraud_challenged = np.sum(
        fraud & (decisions == "TRIGGER_2FA")
    )

    fraud_blocked = np.sum(
        fraud & (decisions == "BLOCK")
    )

    legitimate_allowed = np.sum(
        legitimate & (decisions == "ALLOW")
    )

    legitimate_challenged = np.sum(
        legitimate & (decisions == "TRIGGER_2FA")
    )

    legitimate_blocked = np.sum(
        legitimate & (decisions == "BLOCK")
    )

    total_fraud = np.sum(fraud)
    total_legitimate = np.sum(legitimate)

    fraud_capture = (
        fraud_blocked / total_fraud
        if total_fraud > 0
        else 0
    )

    fraud_escape = (
        fraud_allowed / total_fraud
        if total_fraud > 0
        else 0
    )

    legitimate_approval = (
        legitimate_allowed / total_legitimate
        if total_legitimate > 0
        else 0
    )

    legitimate_block_rate = (
        legitimate_blocked / total_legitimate
        if total_legitimate > 0
        else 0
    )

    challenge_rate = np.mean(
        decisions == "TRIGGER_2FA"
    )

    block_rate = np.mean(
        decisions == "BLOCK"
    )

    approval_rate = np.mean(
        decisions == "ALLOW"
    )

    return {
        "fraud_capture_rate": fraud_capture,
        "fraud_escape_rate": fraud_escape,
        "legitimate_approval_rate": legitimate_approval,
        "legitimate_block_rate": legitimate_block_rate,
        "challenge_rate": challenge_rate,
        "block_rate": block_rate,
        "approval_rate": approval_rate
    }


# =========================================================
# THRESHOLD OPTIMIZATION
# =========================================================

def optimize_thresholds(
    y_true,
    probabilities
):

    print("\n" + "=" * 60)
    print("VALIDATION-BASED THREE-TIER THRESHOLD OPTIMIZATION")
    print("=" * 60)

    # -----------------------------------------------------
    # Threshold candidates
    # -----------------------------------------------------

    thresholds = np.arange(
        0.05,
        0.96,
        0.05
    )

    configurations = []

    for allow_threshold in thresholds:

        for block_threshold in thresholds:

            if block_threshold <= allow_threshold:
                continue

            decisions = route_transactions(
                probabilities,
                allow_threshold,
                block_threshold
            )

            metrics = calculate_routing_metrics(
                y_true,
                decisions
            )

            configuration = {
                "allow_threshold": allow_threshold,
                "block_threshold": block_threshold,
                **metrics
            }

            configurations.append(
                configuration
            )

    results = pd.DataFrame(
        configurations
    )

    # -----------------------------------------------------
    # Apply business constraints
    # -----------------------------------------------------

    valid = results[
        (results["fraud_capture_rate"] >= MIN_FRAUD_CAPTURE) &
        (results["legitimate_block_rate"] <= MAX_LEGITIMATE_BLOCK) &
        (results["legitimate_approval_rate"] >= MIN_LEGITIMATE_APPROVAL)
    ].copy()

    print(
        f"\nValid threshold configurations found: "
        f"{len(valid)}"
    )

    # -----------------------------------------------------
    # If valid configurations exist
    # -----------------------------------------------------

    if len(valid) > 0:

        valid = valid.sort_values(
            by=[
                "fraud_capture_rate",
                "legitimate_approval_rate",
                "block_rate"
            ],
            ascending=[
                False,
                False,
                True
            ]
        )

        print("\nTop validation configurations:")

        display_columns = [
            "allow_threshold",
            "block_threshold",
            "fraud_capture_rate",
            "fraud_escape_rate",
            "legitimate_approval_rate",
            "legitimate_block_rate",
            "challenge_rate",
            "block_rate"
        ]

        display_df = valid.head(10).copy()

        for column in [
            "allow_threshold",
            "block_threshold",
            "fraud_capture_rate",
            "fraud_escape_rate",
            "legitimate_approval_rate",
            "legitimate_block_rate",
            "challenge_rate",
            "block_rate"
        ]:
            display_df[column] = (
                display_df[column] * 100
            ).round(2).astype(str) + "%"

        print(
            display_df[
                display_columns
            ].to_string(index=False)
        )

        selected = valid.iloc[0]

        return selected, valid

    # -----------------------------------------------------
    # No valid configuration
    # -----------------------------------------------------

    print(
        "\nWARNING: No configuration satisfied "
        "all business constraints."
    )

    print(
        "Searching for the best compromise..."
    )

    # Score configurations according to business goals
    results["score"] = (
        results["fraud_capture_rate"] * 0.60
        +
        results["legitimate_approval_rate"] * 0.25
        -
        results["legitimate_block_rate"] * 0.15
    )

    results = results.sort_values(
        "score",
        ascending=False
    )

    selected = results.iloc[0]

    print("\nBest compromise:")

    display_columns = [
        "allow_threshold",
        "block_threshold",
        "fraud_capture_rate",
        "fraud_escape_rate",
        "legitimate_approval_rate",
        "legitimate_block_rate",
        "challenge_rate",
        "block_rate"
    ]

    display_df = pd.DataFrame(
        [selected]
    )

    for column in display_columns:
        if column in [
            "allow_threshold",
            "block_threshold"
        ]:
            display_df[column] = (
                display_df[column] * 100
            ).round(2).astype(str) + "%"
        else:
            display_df[column] = (
                display_df[column] * 100
            ).round(2).astype(str) + "%"

    print(
        display_df[
            display_columns
        ].to_string(index=False)
    )

    return selected, results


# =========================================================
# MAIN
# =========================================================

def main():

    print("=" * 70)
    print("BANKSIM - MODEL EVALUATION")
    print("=" * 70)

    # -----------------------------------------------------
    # Load model
    # -----------------------------------------------------

    print("\nLoading trained model...")

    model_bundle = joblib.load(
        MODEL_PATH
    )

    model = model_bundle["model"]

    feature_columns = model_bundle[
        "feature_columns"
    ]

    # -----------------------------------------------------
    # Load splits
    # -----------------------------------------------------

    print(
        "Loading saved validation/test splits..."
    )

    splits = joblib.load(
        SPLITS_PATH
    )

    X_val = splits["X_validation"]
    y_val = splits["y_validation"]

    X_test = splits["X_test"]
    y_test = splits["y_test"]

    # -----------------------------------------------------
    # Ensure feature consistency
    # -----------------------------------------------------

    X_val = X_val.reindex(
        columns=feature_columns,
        fill_value=0
    )

    X_test = X_test.reindex(
        columns=feature_columns,
        fill_value=0
    )

    print("\n" + "=" * 70)
    print("DATA SPLITS")
    print("=" * 70)

    print(
        f"Validation samples : "
        f"{len(X_val):,}"
    )

    print(
        f"Final test samples : "
        f"{len(X_test):,}"
    )

    print(
        f"Feature count      : "
        f"{len(feature_columns)}"
    )

    # =====================================================
    # VALIDATION PROBABILITIES
    # =====================================================

    val_probabilities = model.predict_proba(
        X_val
    )[:, 1]

    # -----------------------------------------------------
    # Optimize thresholds
    # -----------------------------------------------------

    selected, threshold_results = optimize_thresholds(
        y_val,
        val_probabilities
    )

    allow_threshold = float(
        selected["allow_threshold"]
    )

    block_threshold = float(
        selected["block_threshold"]
    )

    print("\n" + "=" * 60)
    print("SELECTED PRODUCTION ROUTING")
    print("=" * 60)

    print(
        f"ALLOW threshold : "
        f"{allow_threshold:.0%}"
    )

    print(
        f"2FA range       : "
        f"{allow_threshold:.0%} - "
        f"{block_threshold:.0%}"
    )

    print(
        f"BLOCK threshold : "
        f"{block_threshold:.0%}"
    )

    print(
        f"Validation fraud capture : "
        f"{selected['fraud_capture_rate']:.2%}"
    )

    print(
        f"Validation fraud escape  : "
        f"{selected['fraud_escape_rate']:.2%}"
    )

    print(
        f"Validation legitimate approval : "
        f"{selected['legitimate_approval_rate']:.2%}"
    )

    print(
        f"Validation legitimate block rate : "
        f"{selected['legitimate_block_rate']:.2%}"
    )

    print(
        "\nThresholds were selected using "
        "VALIDATION data only."
    )

    # =====================================================
    # FINAL HELD-OUT TEST
    # =====================================================

    print("\n" + "=" * 70)
    print("FINAL HELD-OUT TEST")
    print("=" * 70)

    print(
        f"\nFinal test samples: "
        f"{len(X_test):,}"
    )

    test_probabilities = model.predict_proba(
        X_test
    )[:, 1]

    # -----------------------------------------------------
    # Standard 0.50 classification
    # -----------------------------------------------------

    test_predictions = (
        test_probabilities >= 0.50
    ).astype(int)

    print(
        "\n================ CLASSIFICATION REPORT "
        "(0.50 THRESHOLD) ================"
    )

    print(
        classification_report(
            y_test,
            test_predictions,
            digits=4,
            zero_division=0
        )
    )

    test_pr_auc = average_precision_score(
        y_test,
        test_probabilities
    )

    test_roc_auc = roc_auc_score(
        y_test,
        test_probabilities
    )

    print(
        f"PR-AUC Score : "
        f"{test_pr_auc:.4f}"
    )

    print(
        f"ROC-AUC Score: "
        f"{test_roc_auc:.4f}"
    )

    # =====================================================
    # THREE-TIER ROUTING
    # =====================================================

    print("\n" + "=" * 70)
    print("THREE-TIER MERCHANT RISK ROUTING - FINAL TEST")
    print("=" * 70)

    print(
        f"\nALLOW threshold : "
        f"{allow_threshold:.0%}"
    )

    print(
        f"2FA range       : "
        f"{allow_threshold:.0%} - "
        f"{block_threshold:.0%}"
    )

    print(
        f"BLOCK threshold : "
        f"{block_threshold:.0%}"
    )

    decisions = route_transactions(
        test_probabilities,
        allow_threshold,
        block_threshold
    )

    # -----------------------------------------------------
    # Decision distribution
    # -----------------------------------------------------

    decision_counts = pd.Series(
        decisions
    ).value_counts()

    total = len(decisions)

    print(
        "\n---------------- DECISION DISTRIBUTION ----------------"
    )

    for decision in [
        "ALLOW",
        "TRIGGER_2FA",
        "BLOCK"
    ]:

        count = decision_counts.get(
            decision,
            0
        )

        print(
            f"{decision:<15}"
            f"{count:>6} "
            f"({count / total:.2%})"
        )

    # -----------------------------------------------------
    # Business metrics
    # -----------------------------------------------------

    metrics = calculate_routing_metrics(
        y_test,
        decisions
    )

    # -----------------------------------------------------
    # Fraud routing
    # -----------------------------------------------------

    fraud_mask = (
        np.asarray(y_test) == 1
    )

    print(
        "\n---------------- FRAUD ROUTING ----------------"
    )

    print(
        f"Fraud allowed:    "
        f"{np.sum(fraud_mask & (decisions == 'ALLOW'))}"
    )

    print(
        f"Fraud challenged: "
        f"{np.sum(fraud_mask & (decisions == 'TRIGGER_2FA'))}"
    )

    print(
        f"Fraud blocked:    "
        f"{np.sum(fraud_mask & (decisions == 'BLOCK'))}"
    )

    print(
        f"Fraud capture rate: "
        f"{metrics['fraud_capture_rate']:.2%}"
    )

    print(
        f"Fraud escape rate:  "
        f"{metrics['fraud_escape_rate']:.2%}"
    )

    # -----------------------------------------------------
    # Legitimate routing
    # -----------------------------------------------------

    legitimate_mask = (
        np.asarray(y_test) == 0
    )

    print(
        "\n---------------- LEGITIMATE TRANSACTION ROUTING "
        "----------------"
    )

    print(
        f"Legitimate allowed: "
        f"{np.sum(legitimate_mask & (decisions == 'ALLOW'))}"
    )

    print(
        f"Legitimate challenged: "
        f"{np.sum(legitimate_mask & (decisions == 'TRIGGER_2FA'))}"
    )

    print(
        f"Legitimate blocked: "
        f"{np.sum(legitimate_mask & (decisions == 'BLOCK'))}"
    )

    print(
        f"Legitimate approval: "
        f"{metrics['legitimate_approval_rate']:.2%}"
    )

    print(
        f"Legitimate friction: "
        f"{1 - metrics['legitimate_approval_rate']:.2%}"
    )

    print(
        f"Legitimate block rate: "
        f"{metrics['legitimate_block_rate']:.2%}"
    )

    # -----------------------------------------------------
    # Business metrics
    # -----------------------------------------------------

    print(
        "\n---------------- BUSINESS METRICS ----------------"
    )

    print(
        f"Overall approval rate: "
        f"{metrics['approval_rate']:.2%}"
    )

    print(
        f"Overall 2FA challenge rate: "
        f"{metrics['challenge_rate']:.2%}"
    )

    print(
        f"Overall block rate: "
        f"{metrics['block_rate']:.2%}"
    )

    print(
        f"Fraud capture rate: "
        f"{metrics['fraud_capture_rate']:.2%}"
    )

    print(
        f"Fraud escape rate: "
        f"{metrics['fraud_escape_rate']:.2%}"
    )

    # =====================================================
    # FEATURE IMPORTANCE
    # =====================================================

    print(
        "\n" + "=" * 70
    )

    print(
        "TOP 15 MODEL FEATURE IMPORTANCE"
    )

    print(
        "=" * 70
    )

    importance_df = pd.DataFrame({
        "feature": feature_columns,
        "importance": model.feature_importances_
    }).sort_values(
        "importance",
        ascending=False
    )

    print(
        importance_df.head(15)
        .to_string(index=False)
    )

    # =====================================================
    # SAVE RESULTS
    # =====================================================

    results = {

        "allow_threshold": allow_threshold,

        "block_threshold": block_threshold,

        "validation_selection": {
            "fraud_capture_rate":
                float(
                    selected[
                        "fraud_capture_rate"
                    ]
                ),

            "fraud_escape_rate":
                float(
                    selected[
                        "fraud_escape_rate"
                    ]
                ),

            "legitimate_approval_rate":
                float(
                    selected[
                        "legitimate_approval_rate"
                    ]
                ),

            "legitimate_block_rate":
                float(
                    selected[
                        "legitimate_block_rate"
                    ]
                )
        },

        "test_metrics": metrics,

        "test_pr_auc": test_pr_auc,

        "test_roc_auc": test_roc_auc,

        "feature_importance":
            importance_df,

        "feature_columns":
            feature_columns
    }

    joblib.dump(
        results,
        RESULTS_PATH
    )

    print(
        f"\nEvaluation results saved to: "
        f"{RESULTS_PATH}"
    )

    print("\n" + "=" * 70)
    print("EVALUATION COMPLETED")
    print("=" * 70)

    print(
        "\nIMPORTANT:"
        "\nProduction thresholds were selected "
        "using validation data only."
        "\nFinal routing performance was measured "
        "on the untouched chronological test set."
    )


if __name__ == "__main__":
    main()