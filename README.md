# Dementia Screening from Brain MRI

AI-based screening tool for early-stage dementia, built as Mini Project I. The system classifies brain MRI slices by dementia stage and explains each prediction with a Grad-CAM heatmap, all served through a web dashboard.

This is a screening aid, not a diagnosis.

## Scope

**First review (current):** MRI-based detection only, plus the web dashboard.

- 2D CNN with transfer learning (ResNet / EfficientNet pretrained on ImageNet) classifies MRI slices into four stages: NonDemented, Very Mild, Mild, Moderate.
- Grad-CAM heatmaps show which brain regions drove each prediction.
- FastAPI backend serves predictions; a React dashboard shows results, confidence, heatmaps and model metrics.

**Later phases:** speech and text analysis (pause patterns, speech rate, acoustic features via wav2vec 2.0 / Whisper; language features via BERT-style models), trained on DementiaBank / ADReSS, fused with the MRI model.

## Dataset

[OASIS Alzheimer's Detection Multi-Class Dataset](https://www.kaggle.com/datasets/shreyanmohanty/oasis-alzheimers-detection-multi-class-dataset) (Kaggle), built from the OASIS-1 study:

- 416 subjects, real research data. Source: Marcus et al., *Open Access Series of Imaging Studies (OASIS): Cross-sectional MRI Data in Young, Middle Aged, Nondemented, and Demented Older Adults*, Journal of Cognitive Neuroscience, doi:10.1162/jocn.2007.19.9.1498.
- 4 classes: NonDemented, VeryMild, Mild, Moderate (Clinical Dementia Rating stages).
- Skull-stripped, 224x224, ready for pretrained CNNs.
- Patient-level train/test split, so test accuracy is not inflated by slice leakage.
- Classes are imbalanced: training uses weighted loss / sampling.
- Check the license terms on the Kaggle page before submission or publication.

Alzheimer's disease accounts for roughly 60-70% of dementia cases ([WHO](https://www.who.int/news-room/fact-sheets/detail/dementia)), and OASIS labels are dementia severity ratings, so this dataset fits a dementia screening project. Known limitation: the model is trained on Alzheimer's-dominant data and will not distinguish other dementia types (vascular, Lewy body, frontotemporal).

## Approach

1. **Data:** download the Kaggle set into `data/` (excluded from git), inspect class balance, split train/val/test by patient, never by slice. For the first review, train on a stratified subset (same class mix, still patient-split) to keep training time short.
2. **Preprocess:** resize, normalize, light augmentation (flip, small rotation, brightness). Class weights to handle imbalance.
3. **Model:** baseline CNN first, then transfer learning on ResNet / EfficientNet.
4. **Evaluate:** accuracy, precision, recall, F1, confusion matrix, ROC-AUC on the held-out test set. Recall on the impaired classes matters most for screening. Every reported number comes from the held-out test set.
5. **Explain:** Grad-CAM heatmap per prediction.
6. **Serve:** FastAPI endpoint taking an MRI image, returning prediction, confidence and heatmap.
7. **Dashboard:** upload a scan, view result with confidence, Grad-CAM overlay, and a model metrics page, with a clear "screening aid, not a diagnosis" disclaimer.

## Repository layout

```
data/        dataset lives here locally (not committed); see data/README.md
notebooks/   exploration and training notebooks
src/         preprocessing, model and training code
api/         FastAPI inference service
dashboard/   web dashboard
models/      trained weights live here locally (not committed)
docs/        review notes, references, decisions
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Then download the dataset from Kaggle into `data/` (see `data/README.md`).

## Team

Mini Project I, guided by Dr. Vaidehi M.

Gaurov Shanbhag, Avaneesh, Avyukth, Rishikesh
