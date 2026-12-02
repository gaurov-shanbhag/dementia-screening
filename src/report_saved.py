"""Build docs/baseline_results.json (reported 3-class metrics) from saved test probabilities.
Used for the 4-output model, whose Mild and Moderate probabilities are summed.
Usage: python src/report_saved.py --probs docs/test_probs.npz --prev docs/baseline_results_4class.json --n-out 4
"""
import argparse, json, numpy as np
from train_baseline import evaluate, to_reported, C

ap = argparse.ArgumentParser(); ap.add_argument("--probs", required=True); ap.add_argument("--prev", required=True)
ap.add_argument("--n-out", type=int, default=4); ap.add_argument("--out", default="docs/baseline_results.json")
a = ap.parse_args()
t = np.load(a.probs); prev = json.load(open(a.prev))
res = evaluate(to_reported(t["p"]), np.minimum(t["y"], 2), t["g"])
res.update({"history": prev["history"], "n_out": a.n_out, "arch": "resnet18", "model_file": "models/baseline_resnet18.pt", "classes": C})
json.dump(res, open(a.out, "w"), indent=2); print(json.dumps({k: res[k] for k in ("test_slice", "test_subject")})[:600])
