import pandas as pd
import numpy as np
import os
import joblib
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Ensure the processed directory exists for saving the model
MODEL_DIR = 'data/processed'
if not os.path.exists(MODEL_DIR):
    os.makedirs(MODEL_DIR)

def train_model():
    """Trains an XGBoost model to predict next-day price direction."""
    print("Loading final processed dataset...")
    data_path = 'data/processed/final_stock_sentiment.csv'
    
    if not os.path.exists(data_path):
        print(f"Error: {data_path} not found. Run src/sentiment_analyzer.py first.")
        return
    
    df = pd.read_csv(data_path)
    
    # 1. Feature Selection
    # Features: avg_sentiment, post_count, sentiment_ma_5, daily_return (today's return)
    features = ['avg_sentiment', 'post_count', 'sentiment_ma_5', 'daily_return']
    X = df[features]
    y = df['target']
    
    # 2. Split Data
    # Important: Since this is time-series data, we shouldn't shuffle. 
    # However, for a simple portfolio project, a standard split is often used to start.
    # We will use shuffle=False to respect the chronological order.
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    
    print(f"Training on {len(X_train)} samples, testing on {len(X_test)} samples...")
    
    # 3. Initialize and Train XGBoost
    # We use some standard hyperparameters for a baseline
    model = XGBClassifier(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=5,
        random_state=42,
        use_label_encoder=False,
        eval_metric='logloss'
    )
    
    model.fit(X_train, y_train)
    
    # 4. Evaluation
    y_pred = model.predict(X_test)
    y_probs = model.predict_proba(X_test)[:, 1]
    
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nModel Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # 5. Save Model and Metadata
    model_path = os.path.join(MODEL_DIR, 'sentiment_model.pkl')
    joblib.dump(model, model_path)
    
    # Save the test data for the dashboard to show performance
    # We'll save the original rows from df that correspond to the test set
    test_results = df.iloc[X_test.index].copy()
    test_results['prediction'] = y_pred
    test_results['confidence'] = y_probs
    test_results.to_csv(os.path.join(MODEL_DIR, 'test_predictions.csv'), index=False)
    
    print(f"\nModel saved to {model_path}")
    print(f"Test results saved to {os.path.join(MODEL_DIR, 'test_predictions.csv')}")
    
    # Feature Importance (Optional but good for Data Science projects)
    importances = pd.DataFrame({
        'feature': features,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    print("\nFeature Importance:")
    print(importances)

if __name__ == "__main__":
    train_model()
