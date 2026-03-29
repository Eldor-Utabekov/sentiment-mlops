import os
import mlflow
import torch
import pandas as pd
from transformers import pipeline
from sklearn.metrics import accuracy_score
from sentiment_engine.data import load_data

# 1. MLFLOW CONFIGURATION
# Force MLflow to save in the local directory for consistency
curr_path = os.path.abspath("mlruns")
mlflow.set_tracking_uri(f"file:///{curr_path}")
mlflow.set_experiment("BERT_Deep_Learning_Exp")

def run_bert_experiment():
    """
    Runs an experimental comparison using a pre-trained DistilBERT model.
    Results are logged to a separate MLflow experiment for research tracking.
    """
    with mlflow.start_run(run_name="DistilBERT_v1"):
        # 2. LOAD DATA
        print("📡 Loading dataset for research...")
        df = load_data()
        
        # Using a 200-row sample for a quick experimental snapshot
        test_df = df.sample(200, random_state=42) 
        texts = test_df['text'].tolist()
        
        # Ensure labels are lowercase for a fair comparison
        actuals = test_df['label'].str.lower().tolist()

        # 3. LOAD TRANSFORMER MODEL
        print("🤖 Loading DistilBERT (SST-2 Optimized)...")
        # DistilBERT is 40% smaller and 60% faster than BERT while keeping 97% of its logic
        classifier = pipeline(
            "sentiment-analysis", 
            model="distilbert-base-uncased-finetuned-sst-2-english",
            device=0 if torch.cuda.is_available() else -1
        )

        # 4. RUN INFERENCE
        print("⚙️ Running Deep Learning inference...")
        results = classifier(texts, truncation=True)

        # Map BERT's labels (POSITIVE/NEGATIVE) to dataset labels (positive/negative)
        predictions = [res['label'].lower() for res in results]

        # 5. LOG METRICS
        acc = accuracy_score(actuals, predictions)
        
        mlflow.log_param("model_architecture", "DistilBERT")
        mlflow.log_param("sample_size", 200)
        mlflow.log_metric("accuracy", acc)
        
        print(f"\n✅ BERT Accuracy on sample: {acc:.2%}")
        print(f"📊 Results logged to MLflow under: BERT_Deep_Learning_Exp")

if __name__ == "__main__":
    run_bert_experiment()