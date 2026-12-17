# Inference microservice (Part D) as a container — extra experiment E3.
# Only the service and the verified ONNX model go into the image: no PyTorch, small and fast to start.
#   docker build -t cafe-api .
#   docker run -p 8000:8000 cafe-api            -> http://localhost:8000/docs
FROM python:3.11-slim
WORKDIR /app
COPY service/requirements.txt service/requirements.txt
RUN pip install --no-cache-dir -r service/requirements.txt
COPY service/app.py service/__init__.py service/
COPY artifacts/final_model_gradcam.onnx artifacts/final_model_card.json artifacts/
ENV MODEL_PATH=/app/artifacts/final_model_gradcam.onnx \
    CARD_PATH=/app/artifacts/final_model_card.json \
    MIN_CONFIDENCE=0.60
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "service.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
