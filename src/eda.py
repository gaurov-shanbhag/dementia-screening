import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
C = ["NonDemented", "VeryMild", "Mild-Moderate"]
d = np.load("data/subset.npz")
y = {k: np.minimum(d["y_" + k], 2) for k in ("train", "val", "test")}; g = {k: d["g_" + k] for k in y}
fig = plt.figure(figsize=(11, 6)); gs = fig.add_gridspec(2, 3, height_ratios=[1.1, 1])
ax = fig.add_subplot(gs[0, :]); w = 0.25
for i, sp in enumerate(["train", "val", "test"]):
    ax.bar(np.arange(3) + i * w, [int((y[sp] == c).sum()) for c in range(3)], w, label=f"{sp} ({len(set(g[sp]))} subjects)")
ax.set_xticks(np.arange(3) + w); ax.set_xticklabels(C); ax.set_yscale("log"); ax.set_ylabel("slices (log)"); ax.legend(); ax.set_title("OASIS-1 subset: class balance, subject-level split")
for c in range(3):
    a = fig.add_subplot(gs[1, c]); idx = np.where(y["train"] == c)[0]; a.imshow(d["x_train"][idx[len(idx) // 2]], cmap="gray"); a.set_title(C[c]); a.axis("off")
plt.tight_layout(); plt.savefig("docs/figures/dataset_overview.png", dpi=110)
for sp in y: print(sp, {C[c]: (int((y[sp] == c).sum()), len(set(g[sp][y[sp] == c]))) for c in range(3)}, len(y[sp]), len(set(g[sp])))
