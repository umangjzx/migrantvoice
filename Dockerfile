FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOST=0.0.0.0 PORT=8000 HF_HOME=/tmp/hf
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt \
 && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir sentence-transformers
COPY config.py ./
COPY src ./src
COPY models/lid_ml_model.joblib models/MANIFEST.json models/semantic_router.json ./models/
USER nobody
EXPOSE 8000
CMD ["python", "-m", "src.api"]
