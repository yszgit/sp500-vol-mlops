# Training orchestration and webhook receiver
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MLFLOW_DISABLE_AGENT_HINT=1

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install ".[orchestration]"

RUN useradd --create-home --uid 1000 prefect
USER prefect

EXPOSE 4200

HEALTHCHECK --interval=10s --timeout=5s --start-period=20s --retries=10 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:4200/health')"

CMD ["uvicorn", "volforecast.webhook:app", "--host", "0.0.0.0", "--port", "4200"]