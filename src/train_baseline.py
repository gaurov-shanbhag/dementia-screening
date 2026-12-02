"""ResNet (ImageNet-pretrained) on the subject-split OASIS subset. CPU friendly.

Classes reported everywhere: NonDemented, VeryMild, Mild-Moderate (Mild and Moderate are merged because the
dataset has only 2 Moderate subjects). A model may be trained with 4 outputs (Moderate separate); its Mild and
Moderate probabilities are summed before every evaluation (`to_reported`).
"""
import os, json, time, argparse, numpy as np, torch, torch.nn as nn, torchvision
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, f1_score

C = ["NonDemented", "VeryMild", "Mild-Moderate"]
NC = len(C)
MEAN, STD = 0.5, 0.25

def make_model(n_out=NC, arch="resnet18"):
    m = getattr(torchvision.models, arch)(weights="DEFAULT")
    m.fc = nn.Linear(m.fc.in_features, n_out)
    return m

def to_reported(p):
    """Sum Mild and Moderate probabilities when the model has 4 outputs."""
    if p.shape[1] == 4:
        return np.stack([p[:, 0], p[:, 1], p[:, 2] + p[:, 3]], 1)
    return p

def prep(x, train=False):
    x = torch.from_numpy(x).float().div(255).unsqueeze(1)
    if train:
        if np.random.rand() < 0.5: x = x.flip(3)
        x = x * (0.9 + 0.2 * torch.rand(x.shape[0], 1, 1, 1))
        sh = np.random.randint(-6, 7, 2); x = torch.roll(x, tuple(int(s) for s in sh), (2, 3))
        th = (torch.rand(x.shape[0]) - 0.5) * 0.35  # about +-10 degrees
        A = torch.stack([torch.stack([th.cos(), -th.sin(), torch.zeros_like(th)], 1), torch.stack([th.sin(), th.cos(), torch.zeros_like(th)], 1)], 1)
        x = torch.nn.functional.grid_sample(x, torch.nn.functional.affine_grid(A, x.shape, align_corners=False), padding_mode="zeros", align_corners=False)
    return ((x - MEAN) / STD).repeat(1, 3, 1, 1)

@torch.no_grad()
def predict(m, X, bs=128):
    m.eval(); out = []
    for i in range(0, len(X), bs): out.append(torch.softmax(m(prep(X[i:i+bs])), 1))
    return torch.cat(out).numpy()

def evaluate(p, y, g):
    """p: reported-class probabilities (N,3); y: merged labels; g: subject ids."""
    pred = p.argmax(1); yb = (y > 0).astype(int)
    subj = sorted(set(g)); sp = np.array([p[g == s].mean(0) for s in subj]); sy = np.array([y[g == s][0] for s in subj])
    return {"test_slice": {"accuracy": float((pred == y).mean()), "macro_f1": float(f1_score(y, pred, average="macro", labels=list(range(NC)))),
                           "confusion": confusion_matrix(y, pred, labels=list(range(NC))).tolist(),
                           "report": classification_report(y, pred, labels=list(range(NC)), target_names=C, output_dict=True, zero_division=0),
                           "binary_auc_impaired_vs_non": float(roc_auc_score(yb, 1 - p[:, 0]))},
            "test_subject": {"n": len(subj), "accuracy": float((sp.argmax(1) == sy).mean()),
                             "binary_auc": float(roc_auc_score((sy > 0).astype(int), 1 - sp[:, 0])),
                             "confusion": confusion_matrix(sy, sp.argmax(1), labels=list(range(NC))).tolist()}}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8); ap.add_argument("--data", default="data/subset.npz"); ap.add_argument("--tag", default="")
    ap.add_argument("--n-out", type=int, default=NC); ap.add_argument("--arch", default="resnet18")
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--smooth", type=float, default=0.0); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); torch.manual_seed(a.seed); np.random.seed(a.seed); torch.set_num_threads(1)
    d = dict(np.load(a.data))
    for k in list(d):
        if k.startswith("y_"): d[k + "_m"] = np.minimum(d[k], NC - 1)  # merged labels for reporting
    ytr = np.minimum(d["y_train"], a.n_out - 1); xtr = d["x_train"]
    cnt = np.bincount(ytr, minlength=a.n_out); w = (cnt.sum() / (a.n_out * np.maximum(cnt, 1))) ** 0.5
    crit = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32), label_smoothing=a.smooth)
    m = make_model(a.n_out, a.arch); opt = torch.optim.AdamW(m.parameters(), a.lr / 3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * (len(xtr) // 32 + 1))
    hist, best, start = [], -1, 0
    ck, best_path = f"models/ckpt{a.tag}.pt", f"models/baseline_resnet18{a.tag}.pt"
    if os.path.exists(ck):  # resume after an interruption
        s = torch.load(ck); m.load_state_dict(s["m"]); opt.load_state_dict(s["o"]); sched.load_state_dict(s["s"]); hist, best, start = s["hist"], s["best"], s["ep"]
        print("resumed at epoch", start, flush=True)
    for ep in range(start, a.epochs):
        m.train(); perm = np.random.permutation(len(xtr)); t0 = time.time(); tl = 0
        for i in range(0, len(perm), 32):
            idx = perm[i:i+32]; opt.zero_grad()
            loss = crit(m(prep(xtr[idx], True)), torch.from_numpy(ytr[idx])); loss.backward(); opt.step(); sched.step(); tl += loss.item() * len(idx)
        p = to_reported(predict(m, d["x_val"])); yv = d["y_val_m"]
        f1 = f1_score(yv, p.argmax(1), average="macro", labels=list(range(NC))); acc = float((p.argmax(1) == yv).mean())
        hist.append({"epoch": ep + 1, "train_loss": tl / len(xtr), "val_acc": acc, "val_macro_f1": f1, "secs": time.time() - t0})
        print(json.dumps(hist[-1]), flush=True)
        if f1 > best: best = f1; torch.save(m.state_dict(), best_path)
        torch.save({"m": m.state_dict(), "o": opt.state_dict(), "s": sched.state_dict(), "hist": hist, "best": best, "ep": ep + 1}, ck)
    m.load_state_dict(torch.load(best_path))
    p = to_reported(predict(m, d["x_test"])); res = evaluate(p, d["y_test_m"], d["g_test"])
    res.update({"history": hist, "best_val_macro_f1": best, "n_out": a.n_out, "arch": a.arch, "model_file": best_path, "classes": C})
    json.dump(res, open(f"docs/baseline_results{a.tag}.json", "w"), indent=2)
    np.savez(f"docs/test_probs{a.tag}.npz", p=p, y=d["y_test_m"], g=d["g_test"])
    print("DONE", json.dumps({k: res[k] for k in ("test_slice", "test_subject")})[:3000], flush=True)

if __name__ == "__main__":
    main()
