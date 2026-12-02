# Dementia Screening from Brain MRI

An AI-based screening tool for early-stage dementia. It classifies brain MRI slices into three stages, explains each prediction with a Grad-CAM heatmap, and serves everything through a web dashboard.

This is a screening aid, not a diagnosis.

## What it does

- A 2D CNN (ResNet18, ImageNet-pretrained, fine-tuned) classifies an MRI slice as NonDemented, Very Mild, or Mild-Moderate.
- Grad-CAM shows which brain regions drove each prediction.
- A FastAPI backend serves predictions, heatmaps and model metrics.
- A web dashboard lets a user upload a scan, see the result with confidence and heatmap, and inspect the model's held-out test metrics.

## Results (held-out test set, 62 subjects, none seen in training)

| Metric | Value |
|---|---|
| Slice accuracy (3 classes) | 77.1% |
| Subject accuracy (3 classes) | 79.0% |
| ROC-AUC, healthy vs impaired (slice / subject) | 0.913 / 0.942 |

The model separates healthy from impaired subjects well. Telling the stages apart is harder: F1 is 0.89 for NonDemented, 0.46 for Very Mild and 0.41 for Mild-Moderate. Full tables, confusion matrix and Grad-CAM examples are in [`docs/results.md`](docs/results.md).

## Dataset

[OASIS Alzheimer's Detection Multi-Class Dataset](https://www.kaggle.com/datasets/shreyanmohanty/oasis-alzheimers-detection-multi-class-dataset) (Kaggle), built from the OASIS-1 study:

- 416 subjects with imaging: 316 NonDemented, 70 Very Mild, 28 Mild, 2 Moderate (Clinical Dementia Rating stages).
- **Mild and Moderate are merged into one class, Mild-Moderate (30 subjects),** because only 2 Moderate subjects exist, too few to train or evaluate on.
- Source: Marcus et al., *Open Access Series of Imaging Studies (OASIS): Cross-sectional MRI Data in Young, Middle Aged, Nondemented, and Demented Older Adults*, Journal of Cognitive Neuroscience, doi:10.1162/jocn.2007.19.9.1498.
- Skull-stripped axial slices, 224x224.
- Check the license terms on the Kaggle page before publication.

Alzheimer's disease accounts for roughly 60-70% of dementia cases ([WHO](https://www.who.int/news-room/fact-sheets/detail/dementia)), and OASIS labels are dementia severity ratings. The model is trained on Alzheimer's-dominant data and does not distinguish other dementia types (vascular, Lewy body, frontotemporal).

## Method

1. **Split by subject, never by slice.** The original train and test folders are pooled and re-split by subject, stratified by class, 70/15/15 (train 293, validation 61, test 62 subjects). No subject appears in more than one split. The original test folder was about 90% NonDemented, which is why it was rebuilt.
2. **Subset.** 12 evenly spaced slices per scan, resized to 128x128 grayscale (3660 train, 792 validation, 780 test slices), so the model trains on a CPU.
3. **Preprocess and augment.** Intensity normalisation, horizontal flip, small shifts, brightness jitter. Square-root inverse-frequency class weights in the loss to handle imbalance.
4. **Model.** ResNet18 pretrained on ImageNet, fine-tuned with AdamW and a one-cycle learning-rate schedule for 5 epochs. The released model has 4 outputs (NonDemented, Very Mild, Mild, Moderate); the Mild and Moderate probabilities are summed to give the Mild-Moderate class everywhere (API, dashboard, metrics). The epoch with the best validation macro-F1 is kept.
5. **Evaluate once on the held-out test set.** Accuracy, precision, recall, F1, confusion matrix, ROC-AUC (impaired vs not), and subject-level results (probabilities averaged over a subject's slices).
6. **Explain.** Grad-CAM on the last convolutional block.

Longer runs were tried (more slices of the impaired scans, rotation augmentation, a model trained directly on the 3 merged classes). None beat the released model on the same test set, so the limit is the small number of impaired subjects, not training time.

## Limitations

- Mild-Moderate has 30 subjects in total and 5 in the test set, so its metrics are noisy. Moderate alone (2 subjects) cannot be evaluated.
- Stage-level separation is modest; do not read single-slice stage predictions as clinical staging.
- Grad-CAM heatmaps are broad and not clinically precise.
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

# serve the API and dashboard with the included trained model
uvicorn api.main:app --port 8000
```

Open http://localhost:8000 for the dashboard, http://localhost:8000/docs for the API.

API: `POST /predict` (image file, returns class, confidence, probabilities, Grad-CAM overlay), `GET /metrics`, `GET /health`.

To rebuild from the data (see `data/README.md`):

```bash
python src/prepare_data.py --raw data/raw --out data/subset.npz --per-scan 12
python src/train_baseline.py --epochs 5 --n-out 4     # writes models/baseline_resnet18.pt and docs/baseline_results.json
python src/eda.py && python src/evaluate_plots.py    # figures and docs/results.md
```

The released weights were trained by an earlier revision of `train_baseline.py` (commit 5c0ab54: same settings, without rotation augmentation); rerunning the current script gives close but not identical numbers.
