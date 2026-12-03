"""Integration test against the running stack (API + frontend containers, MLflow, Postgres).

Skipped unless VOLFORECAST_API_URL is set. CI's `api-integration` job runs it after
`docker compose up` and a synthetic training run; locally:

    docker compose up -d --build --wait
    python -m volforecast.train --synthetic
    curl -X POST localhost:8000/model/reload
    export VOLFORECAST_API_URL=http://localhost:8000
    export VOLFORECAST_DATABASE_URL=postgresql+psycopg://volforecast:volforecast@localhost/volforecast
    export VOLFORECAST_FRONTEND_URL=http://localhost:8080
    pytest -m integration -v
"""

from __future__ import annotations

import os
import time

import httpx
import pytest
from sqlalchemy import create_engine, text

API_URL = os.getenv("VOLFORECAST_API_URL", "")
DATABASE_URL = os.getenv("VOLFORECAST_DATABASE_URL", "")
FRONTEND_URL = os.getenv("VOLFORECAST_FRONTEND_URL", "")

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not API_URL, reason="VOLFORECAST_API_URL not set (needs running stack)"),
]

ROW = {
    "permno": 10001,
    "as_of_date": "2025-03-14",
    "rv_d": 0.18,
    "rv_w": 0.22,
    "rv_m": 0.25,
    "mkt_rv_w": 0.16,
    "ret_m": 0.03,
    "log_volume_ratio": 0.1,
}


@pytest.fixture(scope="module")
def api():
    with httpx.Client(base_url=API_URL, timeout=30) as client:
        deadline = time.monotonic() + 120
        while True:  # wait until the container has loaded the champion
            try:
                if client.get("/ready").status_code == 200:
                    break
            except httpx.TransportError:
                pass
            if time.monotonic() > deadline:
                pytest.fail(f"API at {API_URL} not ready: {client.get('/health').text}")
            time.sleep(2)
        yield client


def test_container_serves_the_champion(api):
    health = api.get("/health").json()
    assert health["status"] == "ok" and health["model_loaded"]
    assert health["prediction_log"] == "ok"
    assert api.get("/model").json()["alias"] == "champion"


def test_container_predicts_and_logs_to_postgres(api):
    resp = api.post("/predict", json={"instances": [ROW, ROW], "source": "integration"})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert len(body["predictions"]) == 2
    assert all(0 < p["forecast_rv"] < 5 for p in body["predictions"])

    if not DATABASE_URL:
        pytest.skip("VOLFORECAST_DATABASE_URL not set: prediction log not checked")
    engine = create_engine(DATABASE_URL)
    query = text("SELECT count(*), min(source) FROM predictions WHERE request_id = :rid")
    deadline = time.monotonic() + 10  # rows are written right after the response
    while True:
        with engine.connect() as conn:
            count, source = conn.execute(query, {"rid": body["request_id"]}).one()
        if count == 2 or time.monotonic() > deadline:
            break
        time.sleep(0.5)
    engine.dispose()
    assert (count, source) == (2, "integration")


def test_container_rejects_invalid_input(api):
    resp = api.post("/predict", json={"instances": [{**ROW, "rv_m": -1.0}]})
    assert resp.status_code == 422


def test_container_exposes_prometheus_metrics(api):
    text_ = api.get("/metrics").text
    assert 'volapi_http_requests_total{method="POST",route="/predict",status="200"}' in text_
    assert "volapi_model_loaded 1.0" in text_


def test_frontend_container_gets_a_forecast_from_the_api(api):
    if not FRONTEND_URL:
        pytest.skip("VOLFORECAST_FRONTEND_URL not set")
    form = {k: str(v) for k, v in ROW.items()}
    with httpx.Client(base_url=FRONTEND_URL, timeout=30) as web:
        page = web.get("/")
        assert page.status_code == 200 and "Serving <strong>" in page.text
        result = web.post("/", data=form)
    assert result.status_code == 200, result.text
    assert 'class="big">' in result.text and "Request id" in result.text
