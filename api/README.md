# API

FastAPI service in `main.py`.

```bash
uvicorn api.main:app --port 8000
```

- `POST /predict`: multipart image upload. Returns prediction, confidence, per-class probabilities, impairment probability, input image and Grad-CAM overlay (base64 PNG).
- `GET /metrics`: held-out test metrics from `docs/baseline_results.json`.
- `GET /health`: liveness check.
- `GET /`: the dashboard.
