# MLOps Pipeline — Model Training, Serving & Monitoring

An end-to-end MLOps platform with Argo Workflows for training pipelines, MLflow for experiment tracking and model registry, Flask serving with A/B testing (champion vs challenger), Prometheus metrics for model monitoring, and drift detection alerts.

## Architecture

```
Argo Workflow → MLflow Registry → Flask Serving → Prometheus Monitoring
(validate → train → test → register)   (A/B: champion 90% / challenger 10%)
```

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Training Pipeline | Argo Workflows (DAG) |
| Experiment Tracking | MLflow |
| Model Registry | MLflow + MinIO (S3-compatible) |
| Model Serving | Flask + Gunicorn with Prometheus metrics |
| A/B Testing | In-app traffic splitting by percentage |
| Monitoring | Prometheus alerts for latency, errors, drift |
| CI | GitHub Actions (tests, lint, Trivy scan) |

## Project Structure

```
├── model/
│   ├── training/
│   │   ├── train.py              # Training with MLflow tracking
│   │   └── requirements.txt
│   ├── serving/
│   │   ├── serve.py              # Prediction API with A/B testing
│   │   ├── Dockerfile
│   │   └── requirements.txt
│   └── tests/
│       └── test_model.py         # 5 validation tests (accuracy, F1, edge cases)
├── pipelines/
│   └── training/
│       └── argo-workflow.yaml    # 4-step DAG: validate → train → test → register
├── monitoring/
│   └── alerts/
│       └── model-alerts.yaml     # Latency, error rate, drift detection
├── .github/workflows/
│   └── mlops-ci.yml              # Test, lint, build, scan, validate K8s
└── docs/
    └── architecture.md
```

## Quick Start

### Train a Model
```bash
pip install -r model/training/requirements.txt
python model/training/train.py
```

### Run Model Tests
```bash
pip install pytest
pytest model/tests/ -v
```

### Serve Predictions
```bash
cd model/serving
pip install -r requirements.txt
python serve.py

# Make a prediction
curl -X POST http://localhost:8080/api/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [5.1, 3.5, 1.4, 0.2]}'
```

### A/B Testing
```bash
# Set 10% traffic to challenger model
export CANARY_TRAFFIC_PERCENT=10
python serve.py

# Monitor which model serves each request
curl http://localhost:8080/api/models
```

## Prediction API

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/health` | GET | Health check + model status |
| `/api/predict` | POST | Make a prediction |
| `/api/models` | GET | Active model versions |
| `/metrics` | GET | Prometheus metrics |

### Predict Request
```json
{
  "features": [5.1, 3.5, 1.4, 0.2]
}
```

### Predict Response
```json
{
  "prediction": "setosa",
  "prediction_index": 0,
  "model_version": "champion",
  "latency_ms": 1.23
}
```

## Model Monitoring Alerts

| Alert | Condition | Severity |
|-------|-----------|----------|
| LatencyHigh | P95 >500ms for 2m | Warning |
| ServingDown | Endpoint unreachable 1m | Critical |
| ErrorRate | >5% errors for 3m | Warning |
| ModelDrift | Class distribution shift >15% for 30m | Warning |

## License

MIT
