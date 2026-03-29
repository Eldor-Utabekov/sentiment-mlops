import os
import joblib
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Sentiment Engine API", version="1.0")

# Load model into memory on startup
MODEL_PATH = os.path.join("models", "baseline_model.pkl")
model = joblib.load(MODEL_PATH)

class SentimentRequest(BaseModel):
    text: str

@app.post("/predict")
def predict(request: SentimentRequest):
    """Returns sentiment prediction for a single string."""
    prediction = model.predict([request.text])[0]
    
    return {
        "text": request.text,
        "sentiment": str(prediction).lower(),
        "version": "v1.0"
    }

@app.get("/health")
def health():
    return {"status": "ready"}