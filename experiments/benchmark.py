import os
import time
import joblib
import torch
import pandas as pd
from transformers import pipeline
from sklearn.metrics import accuracy_score

# Relative pathing for different run environments
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, 'data', 'dataset.csv')
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'baseline_model.pkl')

def run_benchmark():
    print("🚀 Running Head-to-Head: SVC vs. BERT")
    
    if not os.path.exists(DATA_PATH):
        print("❌ Dataset missing.")
        return
    
    df = pd.read_csv(DATA_PATH)
    test_df = df.tail(500)
    X_test = test_df['text'].tolist()
    y_test = test_df['label'].str.lower().tolist()

    # 1. Baseline Model (SVC)
    svc_model = joblib.load(MODEL_PATH)
    t0 = time.time()
    svc_preds = [str(p).lower() for p in svc_model.predict(X_test)]
    svc_time = time.time() - t0
    svc_acc = accuracy_score(y_test, svc_preds)

    # 2. Experimental Model (DistilBERT)
    device = 0 if torch.cuda.is_available() else -1
    bert_pipe = pipeline("sentiment-analysis", 
                         model="distilbert-base-uncased-finetuned-sst-2-english", 
                         device=device)

    t1 = time.time()
    raw_preds = bert_pipe(X_test, truncation=True)
    bert_preds = [p['label'].lower() for p in raw_preds]
    bert_time = time.time() - t1
    bert_acc = accuracy_score(y_test, bert_preds)

    # Results table
    print("\n" + "="*50)
    print(f"{'Metric':<15} | {'SVC':<15} | {'BERT':<15}")
    print("-" * 50)
    print(f"{'Accuracy':<15} | {svc_acc:>14.2%} | {bert_acc:>14.2%}")
    print(f"{'Inference (s)':<15} | {svc_time:>14.3f} | {bert_time:>14.3f}")
    print("="*50)

    print(f"\n💡 Note: SVC is {bert_time/svc_time:.1f}x faster than BERT.")

if __name__ == "__main__":
    run_benchmark()