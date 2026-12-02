"""Build a subject-level split of the OASIS multi-class set and cache a slice subset as .npz.

Usage: python src/prepare_data.py --raw data/raw --out data/subset.npz --per-scan 12 --size 128
raw/ holds the extracted `train/` and `test/` class folders of the Kaggle/OASIS-1 set.
All subjects from both original folders are pooled, then re-split by subject (70/15/15,
stratified by class) so every class is represented in val and test and no subject
appears in more than one split.
"""
import argparse, os, re, json, random, collections
import numpy as np
from PIL import Image

CLASSES = ["NonDemented", "VeryMildDemented", "MildDemented", "ModerateDemented"]
PAT = re.compile(r"(OAS1_\d+)_MR(\d)_(\d+)[_-]nii_slice_(\d+)")

def index(raw):
    scans = collections.defaultdict(dict)  # (subject, scan) -> {slice: path}
    label = {}
    for sp in ("train", "test"):
        for ci, cl in enumerate(CLASSES):
            d = os.path.join(raw, sp, cl)
            if not os.path.isdir(d):
                continue
            for f in sorted(os.listdir(d)):
                m = PAT.match(f)
                if not m:
                    continue
                subj, mr, _, sl = m.group(1), m.group(2), m.group(3), int(m.group(4))
                key = (subj, mr)
                scans[key].setdefault(sl, os.path.join(d, f))  # drop augmented duplicates
                label[subj] = ci
    return scans, label

def split_subjects(label, seed=0):
    rng = random.Random(seed)
    by = collections.defaultdict(list)
    for s, c in sorted(label.items()):
        by[c].append(s)
    split = {}
    for c, subs in by.items():
        rng.shuffle(subs)
        n = len(subs)
        nt = max(1, round(n * 0.15)) if n >= 3 else (1 if n == 2 else 0)
        nv = max(1, round(n * 0.15)) if n >= 3 else 0
        for i, s in enumerate(subs):
            split[s] = "test" if i < nt else "val" if i < nt + nv else "train"
    return split

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw"); ap.add_argument("--out", default="data/subset.npz")
    ap.add_argument("--per-scan", type=int, default=12); ap.add_argument("--train-impaired-per-scan", type=int, default=None, help="more slices per scan for impaired subjects in train only"); ap.add_argument("--size", type=int, default=128)
    a = ap.parse_args()
    scans, label = index(a.raw)
    split = split_subjects(label)
    X = {k: [] for k in ("train", "val", "test")}; Y = {k: [] for k in X}; G = {k: [] for k in X}
    for (subj, mr), sl in sorted(scans.items()):
        keys = sorted(sl)
        n = a.per_scan
        if a.train_impaired_per_scan and split[subj] == "train" and label[subj] > 0:
            n = a.train_impaired_per_scan
        idx = np.linspace(0, len(keys) - 1, min(n, len(keys))).round().astype(int)
        for i in sorted(set(idx)):
            im = Image.open(sl[keys[i]]).convert("L").resize((a.size, a.size), Image.BILINEAR)
            X[split[subj]].append(np.asarray(im, dtype=np.uint8)); Y[split[subj]].append(label[subj]); G[split[subj]].append(subj)
    out = {}
    for k in X:
        out[f"x_{k}"] = np.stack(X[k]); out[f"y_{k}"] = np.array(Y[k]); out[f"g_{k}"] = np.array(G[k])
    np.savez_compressed(a.out, **out)
    summ = {k: {"slices": len(Y[k]), "subjects": len(set(G[k])), "per_class_slices": dict(collections.Counter(CLASSES[c] for c in Y[k]))} for k in X}
    json.dump(summ, open(os.path.splitext(a.out)[0] + "_summary.json", "w"), indent=2)
    print(json.dumps(summ, indent=2))
    assert not (set(G["train"]) & set(G["val"])) and not (set(G["train"]) & set(G["test"])) and not (set(G["val"]) & set(G["test"]))

if __name__ == "__main__":
    main()
