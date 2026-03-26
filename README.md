# AI Threat Pattern Detector

Python-based intrusion detection project that combines machine learning prediction, API serving, and a live dashboard for monitoring suspicious traffic patterns.

## Features

- ML-based anomaly and attack detection
- AI-assisted explanation output for predictions
- FastAPI backend for inference endpoints
- Dash frontend for real-time visualization
- Configurable dataset source via environment variables

## Project Structure

```text
AI THREAT PATTERN DETECTOR/
├── src/
│   ├── ai/
│   ├── backend/
│   ├── data/
│   ├── frontend/
│   ├── live_capture/
│   ├── ml/
│   └── config.py
├── scripts/
├── artifacts/
├── requirements.txt
└── README.md
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

## Run

Train the model:

```bash
python scripts/train_model.py
```

Start backend:

```bash
python scripts/run_backend.py
```

Start dashboard:

```bash
python scripts/run_dashboard.py
```

Run all-in-one flow:

```bash
python scripts/run_all.py
```

## API

- `GET /health` for service health
- `POST /predict` for threat prediction from log input
- `POST /predict-live` for live capture prediction flow

## Output Artifacts

Model outputs are generated in `artifacts/` during training.