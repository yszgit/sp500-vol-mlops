# Frontend image. Build from the repo root:
#   docker build -f docker/frontend/Dockerfile -t sp500-vol/frontend:local .
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
# The frontend only needs volforecast.config, not the ML stack: install the package without
# its dependencies, then the `frontend` extra from pyproject.toml (keep the two in sync).
RUN pip install --no-deps . \
    && pip install "python-dotenv>=1.0" "flask>=3.0" "httpx>=0.27" "gunicorn>=22"

RUN useradd --create-home --uid 1000 web
USER web

EXPOSE 8080

HEALTHCHECK --interval=10s --timeout=5s --start-period=10s --retries=10 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8080/healthz')"

CMD ["gunicorn", "--bind", "0.0.0.0:8080", "--workers", "2", "--access-logfile", "-", \
     "volforecast.frontend.app:create_app()"]
