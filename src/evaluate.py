import os
import joblib
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, average_precision_score
from preprocess import load_and_clean_data, prepare_features, ARTIFACTS_DIR

def evaluate():
    model_path = os.path.join(ARTIFACTS_DIR, "fraud_model.joblib")
    if not os.path.exists(model_path):
        raise FileNotFoundError("Model artifact missing. Run src/train.py first.")
        
    model = joblib.load(model_path)
    df = load_and_clean_data()
    _, X_test, _, y_test = prepare_features(df, is_training=True)
    
    y_probs = model.predict_proba(X_test)[:, 1]
    y_pred_default = (y_probs >= 0.5).astype(int)
    
    print("================ CLASSIFICATION REPORT (0.50 Threshold) ================")
    print(classification_report(y_test, y_pred_default))
    print(f"PR-AUC Score: {average_precision_score(y_test, y_probs):.4f}")
    
    # Banking Sensitive Threshold Evaluation (e.g., 20% or 37%)
    threshold = 0.37
    y_pred_tuned = (y_probs >= threshold).astype(int)
    cm = confusion_matrix(y_test, y_pred_tuned)
    
    print(f"\n================ CONFUSION MATRIX ({threshold*100}% Alert Threshold) ================")
    print(f"True Negatives (Allowed Safe): {cm[0, 0]}")
    print(f"False Positives (Customer Friction): {cm[0, 1]}")
    print(f"False Negatives (Missed Fraud): {cm[1, 0]}")
    print(f"True Positives (Caught Fraud): {cm[1, 1]}")
    
    # Top Features
    feature_names = joblib.load(os.path.join(ARTIFACTS_DIR, "feature_columns.joblib"))
    importances = pd.DataFrame({
        'feature': feature_names,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\n================ TOP 5 FRAUD INDICATORS ================")
    print(importances.head(5).to_string(index=False))

if __name__ == "__main__":
    evaluate()