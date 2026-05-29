"""
FastAPI sentiment analysis service with GPU support.
"""
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
import torch

app = FastAPI(title="Sentiment Analysis API", version="1.0.0")

device = 0 if torch.cuda.is_available() else -1
classifier = pipeline(
    "sentiment-analysis",
    model="bert-base-uncased",
    device=device
)

class TextInput(BaseModel):
    text: str

class Prediction(BaseModel):
    label: str
    score: float

@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "gpu": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    }

@app.post("/predict", response_model=Prediction)
async def predict(input: TextInput):
    result = classifier(input.text)[0]
    return Prediction(label=result["label"], score=round(result["score"], 4))
