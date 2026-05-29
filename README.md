# Sentiment Analysis Engine 🎯

End-to-end sentiment analysis using transformer models (BERT/IndoBERT). Includes data preprocessing, fine-tuning, inference, and REST API deployment.

## Features

- **Data Preprocessing** — Text cleaning, tokenization, and dataset splitting
- **Fine-tuning** — BERT/IndoBERT fine-tuning with PyTorch
- **GPU Support** — CUDA and ROCm compatible
- **REST API** — FastAPI deployment for real-time inference
- **Batch Inference** — Process large datasets efficiently

## Quick Start

```bash
pip install -r requirements.txt
python train.py --model indobenchmark/indobert-base-p1
```

## API Usage

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Produk ini sangat bagus!"}'
```

## Project Structure

```
├── train.py              # Fine-tuning script
├── predict.py            # Inference script
├── api_service/          # FastAPI deployment
│   └── main.py
├── notebooks/            # Jupyter notebooks
│   └── exploration.ipynb
└── requirements.txt
```
