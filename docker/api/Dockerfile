# Model API image. Build from the repo root (it installs the volforecast package):
#   docker build -f docker/api/Dockerfile -t sp500-vol/api:local .
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MLFLOW_DISABLE_AGENT_HINT=1

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[api]"

# Run as a non-root user; MLflow downloads the model into a temp dir it owns
RUN useradd --create-home --uid 1000 api
USER api

EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=5s --start-period=20s --retries=10 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

# One worker: the model is held in memory per process and requests are CPU-light
CMD ["uvicorn", "volforecast.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
