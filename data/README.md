# Data

The dataset is not committed to git. Download it from Kaggle:

https://www.kaggle.com/datasets/shreyanmohanty/oasis-alzheimers-detection-multi-class-dataset

With the Kaggle CLI:

```bash
kaggle datasets download -d shreyanmohanty/oasis-alzheimers-detection-multi-class-dataset -p data/
unzip data/oasis-alzheimers-detection-multi-class-dataset.zip -d data/
```

Notes:

- Built from OASIS-1 (416 subjects). Cite Marcus et al., doi:10.1162/jocn.2007.19.9.1498.
- 4 original classes: NonDemented, VeryMild, Mild, Moderate. Mild and Moderate are reported together as Mild-Moderate (only 2 Moderate subjects exist).
- Always split by subject. Slices from one subject in both train and test inflate accuracy.
- Classes are imbalanced; training code uses weighted loss / sampling.

## Preparing the training subset

Extract the dataset so `data/raw/train/` and `data/raw/test/` contain the class folders, then run:

```bash
python src/prepare_data.py --raw data/raw --out data/subset.npz --per-scan 12
```

This pools the original train and test folders and re-splits by subject (70/15/15, stratified by class), keeping 12 evenly spaced slices per scan at 128x128. Subject overlap between splits is checked by an assertion.
