"""Numeric observations computed from one Grad-CAM map and one prediction (numpy only)."""
import numpy as np

TISSUE_MIN = 30   # grey level (0-255) above which a pixel counts as brain tissue
HIGH = 0.6        # a pixel is "high influence" at or above this normalised Grad-CAM value
MID = 0.5         # used for the spread (focal vs diffuse) measure


def analyze_cam(cam, gray, probs):
    """cam: HxW floats in [0,1] (min-max normalised Grad-CAM). gray: HxW uint8 slice. probs: reported class probabilities."""
    cam = np.asarray(cam, float); h, w = cam.shape
    tissue = np.asarray(gray) >= TISSUE_MIN
    ys, xs = np.mgrid[0:h, 0:w]
    tot = cam.sum() + 1e-8
    py, px = np.unravel_index(int(cam.argmax()), cam.shape)
    order = np.sort(np.asarray(probs, float))[::-1]
    return {
        "peak_xy": [round(float(px) / (w - 1), 3), round(float(py) / (h - 1), 3)],
        "centroid_xy": [round(float((cam * xs).sum() / tot) / (w - 1), 3), round(float((cam * ys).sum() / tot) / (h - 1), 3)],
        "tissue_area_frac": round(float(tissue.mean()), 3),
        "high_frac_of_tissue": round(float((cam[tissue] >= HIGH).mean()) if tissue.any() else 0.0, 3),
        "influence_on_tissue": round(float((cam * tissue).sum() / tot), 3),
        "spread_area_frac": round(float((cam >= MID).mean()), 3),
        "prob_margin": round(float(order[0] - order[1]), 3),
        "thresholds": {"tissue_min_gray": TISSUE_MIN, "high": HIGH, "spread": MID},
    }
