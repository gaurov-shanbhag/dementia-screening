"""ResNet18 (ImageNet-pretrained) baseline on the subject-split OASIS subset. CPU friendly."""
import json, time, argparse, numpy as np, torch, torch.nn as nn, torchvision
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, f1_score

C = ["NonDemented", "VeryMild", "Mild", "Moderate"]
MEAN, STD = 0.5, 0.25

def make_model():
    m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT)
    m.fc = nn.Linear(m.fc.in_features, 4)
    return m

def prep(x, train=False):
    x = torch.from_numpy(x).float().div(255).unsqueeze(1)
    if train:
        if np.random.rand() < 0.5: x = x.flip(3)
        x = x * (0.9 + 0.2 * torch.rand(x.shape[0], 1, 1, 1))
        sh = np.random.randint(-6, 7, 2); x = torch.roll(x, tuple(int(s) for s in sh), (2, 3))
    return ((x - MEAN) / STD).repeat(1, 3, 1, 1)

@torch.no_grad()
def predict(m, X, bs=128):
    m.eval(); out = []
    for i in range(0, len(X), bs): out.append(torch.softmax(m(prep(X[i:i+bs])), 1))
    return torch.cat(out).numpy()

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--epochs", type=int, default=6); ap.add_argument("--data", default="data/subset.npz")
    a = ap.parse_args(); torch.manual_seed(0); np.random.seed(0); torch.set_num_threads(1)
    d = np.load(a.data); xtr, ytr = d["x_train"], d["y_train"]
    cnt = np.bincount(ytr, minlength=4); w = (cnt.sum() / (4 * np.maximum(cnt, 1))) ** 0.5
    crit = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32))
    m = make_model(); opt = torch.optim.AdamW(m.parameters(), 3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=a.epochs * (len(xtr) // 32 + 1))
    hist, best = [], -1
    for ep in range(a.epochs):
        m.train(); perm = np.random.permutation(len(xtr)); t0 = time.time(); tl = 0
        for i in range(0, len(perm), 32):
            idx = perm[i:i+32]; opt.zero_grad()
            loss = crit(m(prep(xtr[idx], True)), torch.from_numpy(ytr[idx])); loss.backward(); opt.step(); sched.step(); tl += loss.item() * len(idx)
        p = predict(m, d["x_val"]); yv = d["y_val"]
        f1 = f1_score(yv, p.argmax(1), average="macro", labels=[0, 1, 2]); acc = float((p.argmax(1) == yv).mean())
        hist.append({"epoch": ep + 1, "train_loss": tl / len(xtr), "val_acc": acc, "val_macro_f1": f1, "secs": time.time() - t0})
        print(json.dumps(hist[-1]), flush=True)
        if f1 > best: best = f1; torch.save(m.state_dict(), "models/baseline_resnet18.pt")
    m.load_state_dict(torch.load("models/baseline_resnet18.pt")); p = predict(m, d["x_test"]); y = d["y_test"]; g = d["g_test"]
    pred = p.argmax(1)
    imp = 1 - p[:, 0]; yb = (y > 0).astype(int)
    subj = sorted(set(g)); sp = np.array([p[g == s].mean(0) for s in subj]); sy = np.array([y[g == s][0] for s in subj])
    res = {"history": hist, "best_val_macro_f1": best,
           "test_slice": {"accuracy": float((pred == y).mean()), "macro_f1_present": float(f1_score(y, pred, average="macro", labels=[0, 1, 2])),
                          "confusion": confusion_matrix(y, pred, labels=[0, 1, 2, 3]).tolist(),
                          "report": classification_report(y, pred, labels=[0, 1, 2, 3], target_names=C, output_dict=True, zero_division=0),
                          "binary_auc_impaired_vs_non": float(roc_auc_score(yb, imp))},
           "test_subject": {"n": len(subj), "accuracy": float((sp.argmax(1) == sy).mean()),
                            "binary_auc": float(roc_auc_score((sy > 0).astype(int), 1 - sp[:, 0])),
                            "confusion": confusion_matrix(sy, sp.argmax(1), labels=[0, 1, 2, 3]).tolist()}}
    json.dump(res, open("docs/baseline_results.json", "w"), indent=2)
    np.savez("docs/test_probs.npz", p=p, y=y, g=g)
    print("DONE", json.dumps({k: res[k] for k in ("test_slice", "test_subject")}, default=str)[:3000], flush=True)

if __name__ == "__main__":
    main()
