"""Prometheus metrics exposed on ``/metrics`` (scraped by Prometheus, shown in Grafana).

HTTP metrics are labelled by route template (``/predict``), never by raw path, to keep
label cardinality bounded.
"""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

HTTP_REQUESTS = Counter(
    "volapi_http_requests_total",
    "HTTP requests handled by the model API",
    ["method", "route", "status"],
)
HTTP_LATENCY = Histogram(
    "volapi_http_request_duration_seconds",
    "HTTP request latency",
    ["method", "route"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)
HTTP_EXCEPTIONS = Counter(
    "volapi_http_exceptions_total",
    "Unhandled exceptions while serving a request",
    ["route"],
)
PREDICTIONS = Counter(
    "volapi_predictions_total",
    "Forecasts served (one per instance, not per request)",
    ["model_version", "source"],
)
BATCH_SIZE = Histogram(
    "volapi_predict_batch_size",
    "Instances per /predict request",
    buckets=(1, 5, 10, 50, 100, 250, 500, 1000),
)
FORECAST_RV = Histogram(
    "volapi_forecast_rv",
    "Distribution of forecast annualized realized vol",
    buckets=(0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1.0, 1.5, 2.0),
)
VALIDATION_ERRORS = Counter(
    "volapi_validation_errors_total",
    "Requests rejected by input validation (HTTP 422)",
)
MODEL_LOADED = Gauge("volapi_model_loaded", "1 if a champion model is loaded, else 0")
MODEL_INFO = Gauge(
    "volapi_model_info",
    "Model currently served (value is always 1)",
    ["model_name", "model_version", "run_name"],
)
MODEL_RELOADS = Counter("volapi_model_reloads_total", "Model reload attempts", ["outcome"])
PREDICTION_LOG_FAILURES = Counter(
    "volapi_prediction_log_failures_total",
    "Prediction batches that could not be written to the prediction log",
)
PREDICTION_LOG_ROWS = Counter(
    "volapi_prediction_log_rows_total",
    "Prediction rows written to the prediction log",
)


def set_model_info(name: str, version: str, run_name: str | None) -> None:
    MODEL_INFO.clear()
    MODEL_INFO.labels(model_name=name, model_version=version, run_name=run_name or "").set(1)
    MODEL_LOADED.set(1)
