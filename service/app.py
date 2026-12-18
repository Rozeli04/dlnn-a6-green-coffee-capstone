"""Asynchronous FastAPI inference microservice (Part D) — Team 03, green-coffee bean quality.

Follows Session 15, Experiment 42 (FastAPI + run_in_threadpool + base64 Grad-CAM), but the model is the
VERIFIED ONNX Runtime session exported in Part B. The ONNX graph returns both the logits and the Grad-CAM map,
so the service does not need PyTorch at all.

Run:   uvicorn service.app:app --host 0.0.0.0 --port 8000
Env:   MODEL_PATH (default artifacts/final_model_gradcam.onnx), CARD_PATH (artifacts/final_model_card.json),
       MIN_CONFIDENCE (default 0.60), TEMPERATURE (default: card["temperature"] if present, else 1.0;
       extra experiment E1 — temperature scaling only corrects the confidence, never the predicted class),
       OOD_PATH (default artifacts/ood_guard.npz; extra experiment E4 — used only when the ONNX model also
       returns the pooled features, i.e. final_model_gradcam_ood.onnx)
"""
import io
import json
import os
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(os.environ.get("MODEL_PATH", ROOT / "artifacts" / "final_model_gradcam.onnx"))
CARD_PATH = Path(os.environ.get("CARD_PATH", ROOT / "artifacts" / "final_model_card.json"))
MIN_CONFIDENCE = float(os.environ.get("MIN_CONFIDENCE", 0.60))

card = json.loads(CARD_PATH.read_text(encoding="utf-8"))
TEMPERATURE = float(os.environ.get("TEMPERATURE", card.get("temperature", 1.0)))
OOD_PATH = Path(os.environ.get("OOD_PATH", ROOT / "artifacts" / "ood_guard.npz"))
CLASSES = card["classes"]
SIZE = int(card.get("input_size", 224))
MEAN = np.array(card.get("mean", [0.485, 0.456, 0.406]), dtype=np.float32)[:, None, None]
STD = np.array(card.get("std", [0.229, 0.224, 0.225]), dtype=np.float32)[:, None, None]

# One session for the whole process: loading is slow, inference is fast ("load once, serve many").
session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
INPUT = session.get_inputs()[0].name
# "Is this a coffee bean?" guard (E4): Mahalanobis distance of the pooled features to the training classes.
OOD = None
if len(session.get_outputs()) >= 3 and OOD_PATH.exists():
    _g = np.load(OOD_PATH)
    OOD = {"means": _g["means"].astype(np.float64), "precision": _g["precision"].astype(np.float64),
           "threshold": float(_g["threshold"])}
STARTED = time.time()
STATS = {"requests": 0, "errors": 0}

app = FastAPI(title="Green-Coffee Bean Quality API – Team 03",
              description="ResNet-18 (ONNX Runtime) + Grad-CAM. Classes: " + ", ".join(CLASSES), version="1.0")


def preprocess(image: Image.Image) -> np.ndarray:
    """Same preprocessing as training (eval transform): RGB, resize 224, scale 0..1, ImageNet normalisation."""
    a = np.asarray(image.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    return ((a.transpose(2, 0, 1) - MEAN) / STD)[None].astype(np.float32)


def colourise(cam: np.ndarray, image: Image.Image, alpha=0.45) -> Image.Image:
    """Bilinear upsampling of the 7x7 map + simple 'jet' colour map (no OpenCV / matplotlib needed)."""
    heat = np.asarray(Image.fromarray(np.uint8(255 * cam)).resize((SIZE, SIZE), Image.Resampling.BILINEAR)) / 255.0
    r = np.clip(1.5 - np.abs(4 * heat - 3), 0, 1); g = np.clip(1.5 - np.abs(4 * heat - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * heat - 1), 0, 1)
    colour = np.stack([r, g, b], -1)
    base = np.asarray(image.convert("RGB").resize((SIZE, SIZE))) / 255.0
    return Image.fromarray(np.uint8(255 * ((1 - alpha) * base + alpha * colour)))


def run_model(image: Image.Image) -> dict:
    """Blocking CPU work (preprocessing + ONNX Runtime + overlay). Executed in a worker thread."""
    import base64
    t0 = time.perf_counter()
    outs = session.run(None, {INPUT: preprocess(image)})
    logits, cam = outs[0], outs[1]
    z = logits[0] / TEMPERATURE; e = np.exp(z - z.max()); probs = e / e.sum()
    k = int(probs.argmax()); conf = float(probs[k])
    buf = io.BytesIO(); colourise(cam[0], image).save(buf, format="PNG")
    low = conf < MIN_CONFIDENCE
    ood_score, ood = None, False
    if OOD is not None:
        f = outs[2][0].astype(np.float64)
        ood_score = float(min((f - mu) @ OOD["precision"] @ (f - mu) for mu in OOD["means"]))
        ood = ood_score > OOD["threshold"]
    if ood:
        message = ("Out of distribution: the image is far from every training bean (it may not be a single "
                   "green-coffee bean, or the capture conditions are very different); the class is not reliable.")
    elif low:
        message = ("Low confidence: the image may not be a single green-coffee bean like the training images; "
                   "please verify manually.")
    else:
        message = "ok"
    out = {
        "predicted_class": CLASSES[k],
        "confidence": round(conf, 4),
        "scores": {c: round(float(p), 4) for c, p in zip(CLASSES, probs)},
        "is_defect": CLASSES[k] == "defect",
        "low_confidence": low,
        "message": message,
        "gradcam_overlay_base64": base64.b64encode(buf.getvalue()).decode("ascii"),
        "inference_ms": round((time.perf_counter() - t0) * 1000, 2),
    }
    if OOD is not None:
        out["out_of_distribution"] = bool(ood)
        out["ood_score"] = round(ood_score, 1)
    return out


@app.get("/")
async def root():
    return {"service": "green-coffee bean quality", "docs": "/docs", "health": "/health", "predict": "POST /predict"}


@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": session is not None, "runtime": f"onnxruntime {ort.__version__}",
            "providers": session.get_providers(), "model_file": MODEL_PATH.name,
            "model_size_mb": round(MODEL_PATH.stat().st_size / 2 ** 20, 2), "classes": CLASSES,
            "input": {"name": INPUT, "shape": [d if isinstance(d, int) else "batch" for d in session.get_inputs()[0].shape]},
            "min_confidence": MIN_CONFIDENCE, "temperature": TEMPERATURE,
            "ood_guard": {"enabled": OOD is not None, "threshold": round(OOD["threshold"], 1) if OOD else None}, "trained_model": {k: card[k] for k in ("model", "seed", "val_macro_f1") if k in card},
            "uptime_s": round(time.time() - STARTED, 1), "requests_served": STATS["requests"], "errors": STATS["errors"]}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    data = await file.read()                                   # non-blocking I/O on the event loop
    try:
        image = Image.open(io.BytesIO(data)); image.load()
    except (UnidentifiedImageError, OSError):
        STATS["errors"] += 1
        raise HTTPException(status_code=400, detail="The uploaded file is not a valid image.")
    # The CPU-bound inference runs in a thread pool, so the event loop keeps accepting other requests.
    result = await run_in_threadpool(run_model, image)
    STATS["requests"] += 1
    result["filename"] = file.filename
    return result


@app.post("/predict_blocking", include_in_schema=False)
async def predict_blocking(file: UploadFile = File(...)):
    """FOR THE EXPERIMENT ONLY (Part D): same work, but called directly inside the async function, so the
    CPU-bound inference blocks the event loop. Used to show why /predict uses run_in_threadpool."""
    data = await file.read()
    image = Image.open(io.BytesIO(data)); image.load()
    result = run_model(image)                                  # blocks the event loop
    STATS["requests"] += 1
    return result
