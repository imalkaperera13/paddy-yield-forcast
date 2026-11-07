# PaddyCast API + dashboard (one image, two services in docker-compose.yml).
# Models and the feature table are NOT baked in: they are mounted read-only at run time
# (models/serving/ from the private Kaggle kernel output; data/processed/serving_features.parquet).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /srv/paddycast
COPY requirements-app.txt .
RUN pip install -r requirements-app.txt

COPY app/ app/
COPY dashboard/ dashboard/
# real Step 6 backtest tables and the shock-season list (committed, small)
COPY results/tables/ results/tables/
RUN mkdir -p models/serving data/processed \
    && useradd --create-home --uid 10001 paddy \
    && chown -R paddy /srv/paddycast
USER paddy

EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" \
    || exit 1
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
