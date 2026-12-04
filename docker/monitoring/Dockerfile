FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[monitoring]" && useradd --create-home --uid 1000 monitor
USER monitor
EXPOSE 9101
CMD ["python", "-m", "volforecast.monitoring.job"]
