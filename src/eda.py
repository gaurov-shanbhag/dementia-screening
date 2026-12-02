import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, json
C=["NonDemented","VeryMild","Mild","Moderate"]
K=["NonDemented","VeryMildDemented","MildDemented","ModerateDemented"]
d=np.load("data/subset.npz"); s=json.load(open("data/subset_summary.json"))
fig=plt.figure(figsize=(11,6)); gs=fig.add_gridspec(2,4,height_ratios=[1.1,1])
ax=fig.add_subplot(gs[0,:]); w=0.25
for i,sp in enumerate(["train","val","test"]):
    v=[s[sp]["per_class_slices"].get(k,0) for k in K]
    ax.bar(np.arange(4)+i*w,v,w,label=f"{sp} ({s[sp]['subjects']} subjects)")
ax.set_xticks(np.arange(4)+w); ax.set_xticklabels(C); ax.set_yscale("log"); ax.set_ylabel("slices (log)"); ax.legend(); ax.set_title("OASIS-1 subset: class balance, subject-level split")
for c in range(4):
    a=fig.add_subplot(gs[1,c]); idx=np.where(d["y_train"]==c)[0]; a.imshow(d["x_train"][idx[len(idx)//2]],cmap="gray"); a.set_title(C[c]); a.axis("off")
plt.tight_layout(); plt.savefig("docs/figures/dataset_overview.png",dpi=110)
