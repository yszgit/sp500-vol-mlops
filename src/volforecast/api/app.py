"""Model API: serves the registered ``@champion`` volatility model over HTTP.

    uvicorn volforecast.api.app:app --host 0.0.0.0 --port 8000

Endpoints
    GET  /health         liveness + whether a model is loaded (always 200)
    GET  /ready          200 once a model is loaded, else 503
    GET  /model          the model being served (registry version, run, features)
    POST /predict        next-week realized vol forecasts for 1..1000 feature rows
    POST /model/reload   re-resolve @champion, e.g. after the retraining flow registers a
                         new version (needs the X-Admin-Token header if ADMIN_TOKEN is set)
    GET  /metrics        Prometheus metrics

Every forecast is written to the prediction log (Postgres) after the response is sent,
so a slow or unavailable database never fails or delays a prediction.
"""

from __future__ import annotations

import logging
import math
import os
import secrets
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import numpy as np
import pandas as pd
from fastapi import BackgroundTasks, FastAPI, Header, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from volforecast import __version__, config
from volforecast.api import metrics
from volforecast.api.model_store import ModelNotReadyError, ModelStore
from volforecast.api.prediction_log import PredictionLog, build_rows
from volforecast.api.schemas import (
    HealthResponse,
    ModelInfo,
    PredictRequest,
    PredictResponse,
)

log = logging.getLogger("volforecast.api")


def create_app(
    store: ModelStore | None = None,
    prediction_log: PredictionLog | None = None,
    admin_token: str | None = None,
) -> FastAPI:
    store = store or ModelStore()
    prediction_log = prediction_log or PredictionLog()
    admin_token = os.getenv("ADMIN_TOKEN", "") if admin_token is None else admin_token

    def _try_load() -> None:
        try:
            loaded = store.load()
            metrics.set_model_info(loaded.name, loaded.version, loaded.run_name)
        except Exception:
            metrics.MODEL_LOADED.set(1 if store.current else 0)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        # Never fail startup: no champion yet or MLflow still booting just means /predict
        # returns 503 and the store retries on the next request.
        _try_load()
        if prediction_log.enabled:
            try:
                prediction_log.ensure_schema()
            except Exception as exc:
                log.warning("Prediction log not ready yet: %s", exc)
        else:
            log.warning("DATABASE_URL not set: predictions will not be logged")
        yield
        prediction_log.dispose()

    app = FastAPI(
        title="S&P 500 volatility forecaster",
        version=__version__,
        description="Next-week (t+1..t+5) annualized realized volatility for S&P 500 stocks.",
        lifespan=lifespan,
    )
    app.state.store = store
    app.state.prediction_log = prediction_log

    @app.middleware("http")
    async def record_metrics(request: Request, call_next):
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        except Exception:
            metrics.HTTP_EXCEPTIONS.labels(route=_route(request)).inc()
            raise
        finally:
            route = _route(request)
            if route != "/metrics":  # don't let Prometheus scrapes dominate the dashboards
                metrics.HTTP_REQUESTS.labels(request.method, route, str(status)).inc()
                metrics.HTTP_LATENCY.labels(request.method, route).observe(
                    time.perf_counter() - start
                )

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        metrics.VALIDATION_ERRORS.inc()
        # FastAPI echoes the offending input back; NaN/inf can't be encoded as JSON, so
        # they are sent as strings instead of crashing the error response.
        return JSONResponse(
            status_code=422, content={"detail": _json_safe(jsonable_encoder(exc.errors()))}
        )

    @app.get("/", include_in_schema=False)
    def root() -> dict:
        return {"service": app.title, "docs": "/docs", "health": "/health"}

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        current = store.current
        return HealthResponse(
            status="ok" if current else "degraded",
            model_loaded=current is not None,
            model_version=current.version if current else None,
            prediction_log=prediction_log.status,
        )

    @app.get("/ready")
    def ready() -> dict:
        try:
            loaded = store.get()
        except ModelNotReadyError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return {"ready": True, "model_version": loaded.version}

    @app.get("/model", response_model=ModelInfo)
    def model_info() -> ModelInfo:
        try:
            return ModelInfo(**store.get().info())
        except ModelNotReadyError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/model/reload", response_model=ModelInfo)
    def reload_model(x_admin_token: str | None = Header(default=None)) -> ModelInfo:
        if admin_token and not secrets.compare_digest(x_admin_token or "", admin_token):
            raise HTTPException(status_code=401, detail="invalid or missing X-Admin-Token")
        try:
            loaded = store.load()
        except Exception as exc:
            metrics.MODEL_RELOADS.labels(outcome="error").inc()
            detail = f"reload failed, still serving the previous model: {store.last_error}"
            raise HTTPException(status_code=503, detail=detail) from exc
        metrics.MODEL_RELOADS.labels(outcome="ok").inc()
        metrics.set_model_info(loaded.name, loaded.version, loaded.run_name)
        return ModelInfo(**loaded.info())

    @app.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest, background: BackgroundTasks) -> PredictResponse:
        try:
            loaded = store.get()
        except ModelNotReadyError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        metrics.set_model_info(loaded.name, loaded.version, loaded.run_name)

        rows = [inst.model_dump() for inst in req.instances]
        frame = pd.DataFrame([inst.model_features() for inst in req.instances])
        forecasts = np.asarray(loaded.predict(frame), dtype=float).ravel()
        if forecasts.shape[0] != len(rows) or not np.isfinite(forecasts).all():
            raise HTTPException(status_code=500, detail="model returned invalid forecasts")

        request_id = str(uuid.uuid4())
        info = loaded.info()
        metrics.PREDICTIONS.labels(loaded.version, req.source).inc(len(rows))
        metrics.BATCH_SIZE.observe(len(rows))
        for value in forecasts:
            metrics.FORECAST_RV.observe(value)
        if prediction_log.enabled:
            background.add_task(
                _write_log,
                prediction_log,
                build_rows(request_id, req.source, info, rows, forecasts.tolist()),
            )

        return PredictResponse(
            request_id=request_id,
            horizon_days=config.HORIZON,
            model=ModelInfo(**info),
            predictions=[
                {
                    "permno": row["permno"],
                    "as_of_date": row["as_of_date"],
                    "forecast_rv": float(value),
                    "baseline_rv": row["rv_m"],
                }
                for row, value in zip(rows, forecasts, strict=True)
            ],
        )

    @app.get("/metrics", include_in_schema=False)
    def prometheus_metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app


def _route(request: Request) -> str:
    route = request.scope.get("route")
    return getattr(route, "path", None) or "unmatched"


def _json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe(v) for v in value]
    return value


def _write_log(prediction_log: PredictionLog, rows: list[dict]) -> None:
    try:
        prediction_log.write(rows)
        metrics.PREDICTION_LOG_ROWS.inc(len(rows))
    except Exception as exc:
        metrics.PREDICTION_LOG_FAILURES.inc()
        log.error("Could not write %d prediction rows: %s", len(rows), exc)


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
app = create_app()
