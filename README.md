# Dementia Screening from Brain MRI

An AI-based screening tool for early-stage dementia. It classifies brain MRI slices by dementia stage, explains each prediction with a Grad-CAM heatmap, and serves everything through a web dashboard.

This is a screening aid, not a diagnosis.

## What it does

- A 2D CNN (ResNet18, ImageNet-pretrained, fine-tuned) classifies an MRI slice into four stages: NonDemented, Very Mild, Mild, Moderate.
- Grad-CAM shows which brain regions drove each prediction.
- A FastAPI backend serves predictions, heatmaps and model metrics.
- A web dashboard lets a user upload a scan, see the result with confidence and heatmap, and inspect the model's held-out test metrics.

## Dataset

[OASIS Alzheimer's Detection Multi-Class Dataset](https://www.kaggle.com/datasets/shreyanmohanty/oasis-alzheimers-detection-multi-class-dataset) (Kaggle), built from the OASIS-1 study:

- 416 subjects with imaging: 316 NonDemented, 70 Very Mild, 28 Mild, 2 Moderate (Clinical Dementia Rating stages).
- Source: Marcus et al., *Open Access Series of Imaging Studies (OASIS): Cross-sectional MRI Data in Young, Middle Aged, Nondemented, and Demented Older Adults*, Journal of Cognitive Neuroscience, doi:10.1162/jocn.2007.19.9.1498.
- Skull-stripped axial slices, 224x224.
- Check the license terms on the Kaggle page before publication.

Alzheimer's disease accounts for roughly 60-70% of dementia cases ([WHO](https://www.who.int/news-room/fact-sheets/detail/dementia)), and OASIS labels are dementia severity ratings. The model is trained on Alzheimer's-dominant data and does not distinguish other dementia types (vascular, Lewy body, frontotemporal).

## Method

1. **Split by subject, never by slice.** The original train and test folders are pooled and re-split by subject, stratified by class, 70/15/15 (train 293, validation 61, test 62 subjects). No subject appears in more than one split. The original test folder was about 90% NonDemented, which is why it was rebuilt.
2. **Subset.** 12 evenly spaced slices per scan, resized to 128x128 grayscale (about 5.2k slices), so the model trains on a CPU.
3. **Preprocess and augment.** Intensity normalisation, horizontal flip, small shifts, brightness jitter. Square-root inverse-frequency class weights in the loss to handle imbalance.
4. **Model.** ResNet18 pretrained on ImageNet, final layer replaced with 4 outputs, trained with AdamW and a one-cycle learning-rate schedule. The epoch with the best validation macro-F1 is kept.
5. **Evaluate once on the held-out test set.** Accuracy, precision, recall, F1, confusion matrix, ROC-AUC (impaired vs not), and subject-level results (probabilities averaged over a subject's slices).
6. **Explain.** Grad-CAM on the last convolutional block.

Results and figures are in [`docs/results.md`](docs/results.md).

## Limitations

- Moderate has only 2 subjects in the whole dataset (1 train, 0 validation, 1 test). Its metrics are not reliable.
- Mild has 4 test subjects, so its metrics are noisy.
- Slices are 2D views, so no 3D context is used.
- OASIS-1 is a single-study cross-sectional dataset; performance on other scanners and populations is untested.

## Repository layout

```
data/        dataset lives here locally (not committed); see data/README.md
notebooks/   exploration notes
src/         data preparation, training, Grad-CAM, plots
api/         FastAPI inference service
dashboard/   web dashboard (served by the API)
models/      trained weights
docs/        results, figures, metrics
```

## Setup and run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. place the extracted dataset (train/ and test/ class folders) in data/raw/
python src/prepare_data.py --raw data/raw --out data/subset.npz
# 2. train and evaluate
python src/train_baseline.py --epochs 5
# 3. figures
python src/evaluate_plots.py
# 4. serve the API and dashboard
uvicorn api.main:app --port 8000
```

Open http://localhost:8000 for the dashboard, http://localhost:8000/docs for the API.

API: `POST /predict` (image file, returns class, confidence, probabilities, Grad-CAM overlay), `GET /metrics`, `GET /health`.
