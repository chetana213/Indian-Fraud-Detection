import os
import joblib
from sklearn.ensemble import RandomForestClassifier
from preprocess import load_and_clean_data, prepare_features, ARTIFACTS_DIR

def train_model():
    print("Loading and preprocessing data...")
    df = load_and_clean_data()
    X_train, X_test, y_train, y_test = prepare_features(df, is_training=True)
    
    print(f"Training on {len(X_train)} samples across {X_train.shape[1]} features...")
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        class_weight='balanced',
        random_state=42
    )
    model.fit(X_train, y_train)
    
    model_path = os.path.join(ARTIFACTS_DIR, "fraud_model.joblib")
    joblib.dump(model, model_path)
    print(f"Model saved successfully to {model_path}")
    
    return model, X_test, y_test

if __name__ == "__main__":
    train_model()