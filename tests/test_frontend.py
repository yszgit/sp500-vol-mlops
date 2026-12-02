"""Frontend, in process: Flask test client -> frontend -> real model API (TestClient)."""

from __future__ import annotations

import re

import httpx
import pytest
from fastapi.testclient import TestClient

from volforecast.api.app import create_app as create_api
from volforecast.api.model_store import ModelStore
from volforecast.api.prediction_log import PredictionLog
from volforecast.api.schemas import FeatureRow
from volforecast.frontend.app import PRESETS, create_app

FORM = {
    "permno": "14593",
    "as_of_date": "2025-06-13",
    **{k: str(v) for k, v in PRESETS["typical"].items()},
}


@pytest.fixture()
def api_client(registry, tmp_path):
    api = create_api(
        ModelStore(tracking_uri=registry),
        PredictionLog(f"sqlite:///{tmp_path / 'p.db'}"),
        admin_token="",
    )
    with TestClient(api) as c:
        yield c


@pytest.fixture()
def frontend(api_client):
    app = create_app(api=api_client, api_url="http://api.test")
    return app.test_client()


def _text(resp) -> str:
    return resp.get_data(as_text=True)


def test_form_shows_the_served_model(frontend):
    resp = frontend.get("/")
    assert resp.status_code == 200
    html = _text(resp)
    assert "Serving <strong>sp500-vol-forecaster</strong> v1" in html
    assert 'name="rv_m"' in html and 'value="0.25"' in html  # prefilled example


def test_submitting_the_form_shows_the_api_forecast(frontend, api_client):
    html = _text(frontend.post("/", data=FORM))
    expected = api_client.post(
        "/predict", json={"instances": [{k: float(v) for k, v in PRESETS["typical"].items()}]}
    ).json()["predictions"][0]["forecast_rv"]
    shown = float(re.search(r'class="big">([\d.]+)%', html).group(1))
    assert shown == pytest.approx(expected * 100, abs=0.05)
    assert "after 2025-06-13" in html
    assert "Naive baseline" in html and "25.0%" in html


def test_presets_pass_api_validation():
    for values in PRESETS.values():
        FeatureRow(**values)


def test_non_numeric_input_is_caught_before_calling_the_api(frontend):
    resp = frontend.post("/", data={**FORM, "rv_w": "abc", "rv_d": ""})
    assert resp.status_code == 422
    html = _text(resp)
    assert "enter a number" in html and "required" in html


def test_api_validation_errors_are_shown_on_the_form(frontend):
    resp = frontend.post("/", data={**FORM, "rv_m": "-0.2"})
    assert resp.status_code == 422
    assert "greater than or equal to 0" in _text(resp)

    resp = frontend.post("/", data={**FORM, "rv_d": "3.0"})  # inconsistent with rv_m
    assert resp.status_code == 422
    assert "inconsistent realized-vol features" in _text(resp)


def test_api_down_is_reported_not_raised():
    def refuse(request):
        raise httpx.ConnectError("connection refused", request=request)

    api = httpx.Client(base_url="http://api.test", transport=httpx.MockTransport(refuse))
    client = create_app(api=api, api_url="http://api.test").test_client()
    assert "not reachable" in _text(client.get("/"))
    resp = client.post("/", data=FORM)
    assert resp.status_code == 422 and "Could not reach the model API" in _text(resp)


def test_no_champion_is_reported():
    def no_model(request):
        return httpx.Response(503, json={"detail": "no sp500-vol-forecaster@champion"})

    api = httpx.Client(base_url="http://api.test", transport=httpx.MockTransport(no_model))
    client = create_app(api=api, api_url="http://api.test").test_client()
    assert "no champion model is registered yet" in _text(client.get("/"))
    assert "503" in _text(client.post("/", data=FORM))


def test_healthz(frontend):
    assert frontend.get("/healthz").get_json() == {"status": "ok"}
