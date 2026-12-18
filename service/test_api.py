"""Automated tests of the inference microservice (extra experiment E2).

Run from the project folder:
    MODEL_PATH=artifacts/final_model_gradcam.onnx CARD_PATH=artifacts/final_model_card.json \
    TEST_IMAGES=<folder with test images> python -m pytest service/test_api.py -v

The tests use FastAPI's TestClient (the real app, in-process, no server needed) and check the contract of
/health and /predict, the error handling, the Grad-CAM payload and that the API gives the same answer as
calling the verified ONNX Runtime session directly.
"""
import asyncio
import base64
import io
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fastapi.testclient import TestClient  # noqa: E402
import service.app as api  # noqa: E402

client = TestClient(api.app)
_ALL = sorted(p for p in Path(os.environ.get("TEST_IMAGES", ".")).rglob("*")
              if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
IMAGES = _ALL[::max(1, len(_ALL) // 8)][:8]                                  # 8 images spread over all classes


def _post(path, name=None, data=None, mime="image/jpeg"):
    data = Path(path).read_bytes() if data is None else data
    return client.post("/predict", files={"file": (name or Path(path).name, data, mime)})


def test_health_reports_model_and_metadata():
    r = client.get("/health")
    assert r.status_code == 200
    h = r.json()
    assert h["status"] == "ok" and h["model_loaded"] is True
    assert h["classes"] == ["defect", "longberry", "peaberry", "premium"]
    assert h["input"]["shape"] == ["batch", 3, 224, 224]                 # dynamic batch axis kept in ONNX
    assert h["model_size_mb"] > 1


@pytest.mark.skipif(not IMAGES, reason="set TEST_IMAGES to a folder of bean images")
@pytest.mark.parametrize("idx", range(4))
def test_predict_contract(idx):
    r = _post(IMAGES[idx])
    assert r.status_code == 200
    out = r.json()
    assert out["predicted_class"] in api.CLASSES
    assert abs(sum(out["scores"].values()) - 1) < 1e-3                  # a probability distribution
    assert out["confidence"] == max(out["scores"].values())
    assert out["predicted_class"] == max(out["scores"], key=out["scores"].get)
    assert out["low_confidence"] == (out["confidence"] < api.MIN_CONFIDENCE)
    assert out["is_defect"] == (out["predicted_class"] == "defect")
    overlay = Image.open(io.BytesIO(base64.b64decode(out["gradcam_overlay_base64"])))
    assert overlay.format == "PNG" and overlay.size == (224, 224)       # Grad-CAM overlay is a valid image


@pytest.mark.skipif(not IMAGES, reason="set TEST_IMAGES to a folder of bean images")
def test_api_matches_direct_onnx_runtime():
    """The service must give exactly the verified ONNX Runtime output (same preprocessing as training)."""
    img = Image.open(IMAGES[0])
    logits = api.session.run(None, {api.INPUT: api.preprocess(img)})[0]
    z = logits[0] / api.TEMPERATURE
    p = np.exp(z - z.max()); p /= p.sum()
    out = _post(IMAGES[0]).json()
    assert out["predicted_class"] == api.CLASSES[int(p.argmax())]
    assert np.allclose([out["scores"][c] for c in api.CLASSES], p, atol=1e-4)


@pytest.mark.skipif(not IMAGES, reason="set TEST_IMAGES to a folder of bean images")
def test_png_and_grayscale_inputs_are_accepted():
    img = Image.open(IMAGES[1]).convert("L")                             # grayscale PNG -> converted to RGB
    buf = io.BytesIO(); img.save(buf, format="PNG")
    r = _post(IMAGES[1], name="gray.png", data=buf.getvalue(), mime="image/png")
    assert r.status_code == 200 and r.json()["predicted_class"] in api.CLASSES


def test_invalid_file_returns_400():
    r = _post("x", name="notes.txt", data=b"this is not an image", mime="text/plain")
    assert r.status_code == 400
    assert "not a valid image" in r.json()["detail"]


def test_missing_file_returns_422():
    assert client.post("/predict").status_code == 422                   # FastAPI validation error


def test_non_bean_image_is_flagged_or_classified():
    """A flat grey square is not a coffee bean: the API must still answer with a valid JSON (never crash)."""
    buf = io.BytesIO(); Image.new("RGB", (300, 300), (128, 128, 128)).save(buf, format="JPEG")
    r = _post("x", name="grey.jpg", data=buf.getvalue())
    assert r.status_code == 200 and isinstance(r.json()["low_confidence"], bool)


@pytest.mark.skipif(not IMAGES, reason="set TEST_IMAGES to a folder of bean images")
def test_concurrent_requests_all_succeed():
    """20 simultaneous requests through the async app (httpx + ASGI transport): no request may fail."""
    import httpx

    async def run():
        transport = httpx.ASGITransport(app=api.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
            async def one(i):
                p = IMAGES[i % len(IMAGES)]
                return await ac.post("/predict", files={"file": (p.name, p.read_bytes(), "image/jpeg")})
            return await asyncio.gather(*[one(i) for i in range(20)])

    responses = asyncio.run(run())
    assert [r.status_code for r in responses] == [200] * 20


@pytest.mark.skipif(api.OOD is None, reason="OOD guard not enabled (needs final_model_gradcam_ood.onnx + ood_guard.npz)")
def test_ood_guard_fields_are_consistent():
    """E4: the guard adds out_of_distribution and ood_score, and the flag follows the stored threshold."""
    assert client.get("/health").json()["ood_guard"]["enabled"] is True
    buf = io.BytesIO(); Image.new("RGB", (300, 300), (30, 90, 200)).save(buf, format="JPEG")
    for data, name in [(buf.getvalue(), "blue.jpg")] + [(p.read_bytes(), p.name) for p in IMAGES[:2]]:
        out = _post("x", name=name, data=data).json()
        assert out["out_of_distribution"] == (out["ood_score"] > api.OOD["threshold"])
