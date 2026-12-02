# Dashboard

Single-page dashboard in `index.html`, served by the API at `/`.

- Screen a scan: upload a slice, see the predicted stage, confidence, class probabilities and the Grad-CAM heatmap.
- Model metrics: held-out test accuracy, ROC-AUC, per-class precision/recall/F1 and the confusion matrix, all read from the real test results.
- A screening-aid disclaimer is shown on every page.
