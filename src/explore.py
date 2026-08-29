import matplotlib.pyplot as plt
import seaborn as sns
from src.preprocess_banksim import load_and_clean_data

def run_eda():
    df = load_and_clean_data()
    fraud_only = df[df['is_fraudulent'] == 1]
    
    # 1. Hourly distribution
    if 'hour' in df.columns:
        plt.figure(figsize=(10, 5))
        fraud_only.groupby('hour').size().plot(kind='bar', color='firebrick')
        plt.title("Fraud Incidents by Hour of Day (India)")
        plt.xlabel("Hour (0-23)")
        plt.ylabel("Fraud Cases")
        plt.tight_layout()
        plt.show()

    # 2. City & Category Distribution
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fraud_only['location'].value_counts().head(10).plot(kind='bar', ax=axes[0], color='skyblue')
    axes[0].set_title("Top 10 Cities with Fraud Cases")
    
    fraud_only['purchase_category'].value_counts().plot(kind='pie', ax=axes[1], autopct='%1.1f%%')
    axes[1].set_title("Fraud by Payment Category")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    run_eda()