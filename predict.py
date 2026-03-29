import os
import joblib
from sklearn.metrics import classification_report
from sentiment_engine.data import load_data

def run_evaluation():
    print("🔍 Testing champion model on holdout set...")
    
    model_path = os.path.join("models", "baseline_model.pkl")
    if not os.path.exists(model_path):
        print(f"❌ No model found at {model_path}. Run train.py first.")
        return

    model = joblib.load(model_path)

    # Test only on the last 500 rows (unseen data)
    df = load_data()
    test_df = df.tail(500)
    
    X_test = test_df['text']
    y_true = test_df['label'].astype(str).str.lower()

    # Inference
    y_pred = model.predict(X_test)
    y_pred = [str(p).lower() for p in y_pred]

    print("\n📊 --- Holdout Performance Report ---")
    print(classification_report(y_true, y_pred))

if __name__ == "__main__":
    run_evaluation()