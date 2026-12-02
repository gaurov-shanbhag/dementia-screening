# api

FastAPI inference service. Takes an MRI image, returns the predicted stage, per-class confidence, and the Grad-CAM heatmap for the dashboard.

Run locally (once a trained model exists in `models/`):

```bash
uvicorn api.main:app --reload
```
