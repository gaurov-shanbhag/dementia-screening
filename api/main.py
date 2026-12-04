"""FastAPI inference service: prediction + Grad-CAM overlay + model metrics + dashboard."""
import base64, io, json, os, sys
import numpy as np, torch
from PIL import Image
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import matplotlib
matplotlib.use("Agg")
from matplotlib import cm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "api"))
from train_baseline import make_model, prep, to_reported, C  # noqa: E402
from gradcam import GradCAM  # noqa: E402
from analysis import analyze_cam  # noqa: E402

LABELS = ["NonDemented", "Very Mild", "Mild-Moderate"]
SIZE = 128
app = FastAPI(title="Dementia Screening from Brain MRI", version="1.0")
_model = None
_cam = None

def model():
    global _model
    if _model is None:
        cfg = json.load(open(os.path.join(ROOT, "docs", "baseline_results.json")))
        m = make_model(cfg.get("n_out", 3), cfg.get("arch", "resnet18"))
        m.load_state_dict(torch.load(os.path.join(ROOT, "models", "baseline_resnet18.pt"), map_location="cpu")); _model = m.eval()
        global _cam; _cam = GradCAM(_model)
    return _model

def to_png_b64(arr):
    buf = io.BytesIO(); Image.fromarray(arr).save(buf, "PNG"); return base64.b64encode(buf.getvalue()).decode()

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/metrics")
def metrics():
    p = os.path.join(ROOT, "docs", "baseline_results.json")
    if not os.path.exists(p):
        raise HTTPException(404, "Run src/train_baseline.py first")
    r = json.load(open(p)); r["labels"] = LABELS; return r

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        im = Image.open(io.BytesIO(await file.read())).convert("L").resize((SIZE, SIZE), Image.BILINEAR)
    except Exception:
        raise HTTPException(400, "Could not read the image. Upload a PNG or JPG brain MRI slice.")
    g = np.asarray(im, dtype=np.uint8)
    x = prep(g[None])
    model(); probs, _, _ = _cam(x)
    rep = to_reported(probs[None])[0]; t = int(rep.argmax())
    # Grad-CAM for the logit of the reported class (for a 4-output model, the stronger of Mild / Moderate)
    tgt = t if len(probs) == len(rep) or t < 2 else 2 + int(np.argmax(probs[2:]))
    probs, cam, _ = _cam(x, tgt); probs = rep
    heat = (cm.jet(cam)[..., :3] * 255).astype(np.uint8)
    base = np.stack([g] * 3, -1).astype(float)
    overlay = (0.55 * base + 0.45 * heat).clip(0, 255).astype(np.uint8)
    return {"prediction": LABELS[t], "confidence": float(probs[t]),
            "probabilities": {LABELS[i]: float(probs[i]) for i in range(len(LABELS))},
            "impaired_probability": float(1 - probs[0]),
            "heatmap_png_base64": to_png_b64(overlay), "input_png_base64": to_png_b64(g),
            "analysis": analyze_cam(cam, g, probs),
            "disclaimer": "Screening aid, not a diagnosis."}

app.mount("/figures", StaticFiles(directory=os.path.join(ROOT, "docs", "figures")), name="figures")
app.mount("/", StaticFiles(directory=os.path.join(ROOT, "dashboard"), html=True), name="dashboard")
