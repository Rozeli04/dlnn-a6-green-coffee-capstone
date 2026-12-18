# Green-Coffee Bean Quality Inspection — End-to-End Deep Learning Capstone

**Deep Learning and Neural Networks · Assignment VI · Team 03**
Nikole Lizbeth Rosales Zegarra (26207089) · Christian Ricardo Llontop Gonzales (26207069) · Davis Isac Sandoval Espinoza (26207091)

ResNet-18 classifier for green-coffee bean images (*defect, longberry, peaberry, premium*), exported to ONNX,
explained with Grad-CAM, served by an asynchronous FastAPI microservice on ONNX Runtime, and compressed with
INT8 post-training quantization (elective Task 2).

## Colab notebooks (executed)
| Notebook | Content |
|---|---|
| [A6_capstone_cafe](https://colab.research.google.com/drive/1HHOVQTXoyPqmhuHIG4z140QvxLduheLT) | Task 1 Parts A–E and elective Task 2 (PTQ) |
| [A6_mejoras](https://colab.research.google.com/drive/1B7nA57grYuESX7B7fo5XD3zjEyXfQZ2G) | additional experiments M1–M3 |
| [A6_extras](https://colab.research.google.com/drive/1kofCAqrHmtSjIwzEe0ad8u8F9v4Jju2d) | extra experiments E1–E3 |
| [A6_ood_guard](https://colab.research.google.com/drive/1zL6TEkbLNGyiNes3Ko0gVBkVUyge_87i) | extra experiment E4: 'is this a coffee bean?' guard |
| [A6_demo_defensa](https://colab.research.google.com/drive/1kxzgeteqtRy_ejYhj2ZLZNNwWxGEJna3) | live walkthrough for the faculty panel |

The ONNX models (`artifacts/`, 11–45 MB each), the stress-test logs and the result tables are part of the course
submission folder; the dataset is not redistributed (see *Data*).

## Structure
```
A6_capstone_cafe.ipynb      main notebook: runs Parts A–E and Task 2, writes every table and figure
A6_mejoras.ipynb            additional experiments M1–M3 (grid search, custom augmentation, ONNX Runtime on GPU)
A6_extras.ipynb             extra experiments E1–E3 (confidence calibration, API tests, deployment package)
A6_ood_guard.ipynb          extra experiment E4 (out-of-distribution guard for the API)
A6_demo_defensa.ipynb       3-minute live walkthrough for the faculty panel (no retraining)
src/data.py                 custom Dataset, manifest + MD5 duplicate check, deterministic split, augmentation, DataLoaders
src/models.py               ResNet-18 baseline / tuned heads
src/engine.py               training loop: AMP, LR warm-up + cosine, early stopping, best checkpoint
src/export.py               ONNX export (dynamic batch), parity check, latency benchmark, Grad-CAM ONNX graph
src/gradcam.py              hook-based Grad-CAM, overlays, focus area, heat on bean
src/quantize.py             ONNX Runtime dynamic and static (QDQ, calibrated) INT8 quantization
src/calibration.py          temperature scaling, ECE, reliability diagram data
service/app.py              FastAPI service: GET /health, POST /predict (class, confidence, scores, base64 Grad-CAM)
service/stress_test.py      concurrent load test (asyncio + httpx), per-request CSV log + summary
service/test_api.py         11 automated tests of the service (pytest + FastAPI TestClient)
Dockerfile                  container with the service and the verified ONNX model only (no PyTorch)
artifacts/                  final_model.onnx, final_model_gradcam.onnx, INT8 models, final_model_card.json
logs/                       API stress-test logs
results/                    tables (CSV) and figures (PNG)
```

## Run the service
```bash
pip install -r service/requirements.txt
uvicorn service.app:app --host 0.0.0.0 --port 8000        # Swagger UI: http://localhost:8000/docs
curl -F "file=@bean.jpg" http://localhost:8000/predict
python service/stress_test.py --url http://localhost:8000 --images <folder with images> --clients 20 --requests 10
```

## Tests and container
```bash
MODEL_PATH=artifacts/final_model_gradcam.onnx CARD_PATH=artifacts/final_model_card.json \
TEST_IMAGES=<folder with images> python -m pytest service/test_api.py -v
docker build -t cafe-api . && docker run -p 8000:8000 cafe-api     # http://localhost:8000/docs
```
Optional 'is this a coffee bean?' guard (experiment E4): set `MODEL_PATH=artifacts/final_model_gradcam_ood.onnx` and `OOD_PATH=artifacts/ood_guard.npz`;
every response then adds `out_of_distribution` and `ood_score` (threshold = 99th percentile of validation scores).

Optional calibrated confidences (experiment E1): set `TEMPERATURE=<T>` or `CARD_PATH=artifacts/final_model_card_calibrated.json`;
the predicted class never changes, only the confidence.

## Data
USK-Coffee (Universitas Syiah Kuala, CC BY-NC-SA) for training/validation/test; Loja, Ecuador images
(Betancourt Ludeña & Cumbicus, *Ingenius* 35, 2026, CC BY-NC 4.0) as external test. Academic use only.
