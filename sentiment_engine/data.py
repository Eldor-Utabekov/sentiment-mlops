import os
import pandas as pd

# IMDB source: ~50k rows total
DATA_URL = "https://raw.githubusercontent.com/Ankit-Saini-01/IMDB-Sentiment-Analysis/master/IMDB-Dataset.csv"

def load_data():
    """
    Handles local data caching. Downloads from GitHub if dataset.csv is missing.
    """
    data_dir = "data"
    data_path = os.path.join(data_dir, "dataset.csv")
    
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)

    if not os.path.exists(data_path):
        print(f"📡 Fetching raw data from {DATA_URL}...")
        
        full_df = pd.read_csv(DATA_URL)
        
        # Taking 5k rows for faster iteration in the dev phase
        df = full_df.head(5000).copy()
        
        # Standardize for the pipeline
        df = df.rename(columns={'review': 'text', 'sentiment': 'label'})
        
        df.to_csv(data_path, index=False)
        print(f"✅ Dataset cached at {data_path}")
    else:
        df = pd.read_csv(data_path)
    
    return df