import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split

ARTIFACTS_DIR = "artifacts"

def find_dataset() -> str:
    """Finds creditcard.csv in common paths."""
    candidate_paths = [
        "data/creditcard.csv",
        "data/credicard.csv",
        "creditcard.csv",
        "credicard.csv"
    ]
    for path in candidate_paths:
        if os.path.exists(path):
            return path
            
    # Fallback to search any matching csv
    for root, _, files in os.walk("."):
        for f in files:
            if f.lower().startswith("credi") and f.endswith(".csv"):
                return os.path.join(root, f)
                
    raise FileNotFoundError("Could not find 'creditcard.csv'. Please check file location.")

def load_and_clean_data(file_path: str = None) -> pd.DataFrame:
    """Loads CSV and applies baseline cleaning and time-feature extraction."""
    if file_path is None:
        file_path = find_dataset()
    
    print(f"Loading dataset from: {file_path}")
    df = pd.read_csv(file_path)
    
    # Drop rows where target label is missing
    df = df.dropna(subset=['is_fraudulent'])
    
    # Numeric imputation
    df['amount'] = df['amount'].fillna(df['amount'].median())
    df['customer_age'] = df['customer_age'].fillna(df['customer_age'].median())
    if 'merchant_id' in df.columns:
        df['merchant_id'] = df['merchant_id'].fillna(0)
        
    # Categorical cleanup
    for col in ['location', 'card_type', 'purchase_category']:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().fillna('Unknown')
            
    # Timestamp feature extraction
    if 'transaction_time' in df.columns:
        df['transaction_time'] = pd.to_datetime(df['transaction_time'], errors='coerce')
        df['hour'] = df['transaction_time'].dt.hour.fillna(0).astype(int)
        
    return df

def prepare_features(df: pd.DataFrame, is_training: bool = True):
    """Encodes features and preserves column ordering for production serving."""
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    
    feature_cols = ['amount', 'customer_age', 'location', 'card_type', 'purchase_category']
    if 'hour' in df.columns:
        feature_cols.append('hour')
        
    X = df[feature_cols]
    X = pd.get_dummies(X, columns=['location', 'card_type', 'purchase_category'], drop_first=True)
    
    if is_training:
        y = df['is_fraudulent'].astype(int)
        joblib.dump(X.columns.tolist(), os.path.join(ARTIFACTS_DIR, "feature_columns.joblib"))
        return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    else:
        expected_cols = joblib.load(os.path.join(ARTIFACTS_DIR, "feature_columns.joblib"))
        X = X.reindex(columns=expected_cols, fill_value=0)
        return X