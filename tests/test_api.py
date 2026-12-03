"""Model API, in process: a real champion trained on synthetic data into a throwaway MLflow
store, served through FastAPI's TestClient, with a SQLite prediction log."""

from __future__ import annotations

import mlflow
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from mlflow.tracking import MlflowClient
from prometheus_client import REGISTRY
from pydantic import ValidationError
from sqlalchemy import func, select

from volforecast import config
from volforecast.api.app import create_app
from volforecast.api.model_store import ModelStore
from volforecast.api.prediction_log import PredictionLog, predictions
from volforecast.api.schemas import FeatureRow
from volforecast.train import run_training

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
def registry(tmp_path_factory):
    """Tracking URI of a store whose @champion is a model trained on synthetic data."""
    root = tmp_path_factory.mktemp("mlflow")
    uri = f"sqlite:///{root / 'mlflow.db'}"
    mlflow.set_tracking_uri(uri)
    mlflow.create_experiment("pytest-api", artifact_location=(root / "artifacts").as_uri())
    out = run_training(
        synthetic=True,
        tracking_uri=uri,
        experiment="pytest-api",
        candidates=[
            ("naive_rv_m", "naive", {}),
            ("har_ols", "har_ols", {}),
            ("harx_ridge_a10", "harx_ridge", {"alpha": 10.0}),
        ],
    )
    assert out["champion"] is not None
    return uri


@pytest.fixture()
def db_url(tmp_path):
    return f"sqlite:///{tmp_path / 'predictions.db'}"


@pytest.fixture()
def client(registry, db_url):
    app = create_app(ModelStore(tracking_uri=registry), PredictionLog(db_url), admin_token="")
    with TestClient(app) as c:  # the context manager runs startup (model load)
        yield c


def _logged_rows(db_url: str) -> pd.DataFrame:
    log = PredictionLog(db_url)
    with log.engine.connect() as conn:
        return pd.read_sql(select(predictions), conn)


# --- Serving ---------------------------------------------------------------------------
def test_health_reports_loaded_champion(client):
    body = client.get("/health").json()
    assert body == {
        "status": "ok",
        "model_loaded": True,
        "model_version": "1",
        "prediction_log": "ok",
    }
    assert client.get("/ready").status_code == 200


def test_model_endpoint_describes_registry_version(client, registry):
    info = client.get("/model").json()
    mv = MlflowClient(registry).get_model_version_by_alias(config.MODEL_NAME, config.CHAMPION_ALIAS)
    assert info["version"] == str(mv.version) and info["run_id"] == mv.run_id
    assert info["alias"] == "champion" and info["run_name"] == mv.tags["run_name"]
    assert set(info["features"]) <= set(config.ALL_FEATURES)


def test_predict_matches_the_registered_model(client, registry, splits):
    rows = splits["test"][config.ALL_FEATURES].head(25)
    resp = client.post(
        "/predict", json={"instances": rows.to_dict(orient="records"), "source": "pytest"}
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["horizon_days"] == config.HORIZON
    got = np.array([p["forecast_rv"] for p in body["predictions"]])

    mlflow.set_tracking_uri(registry)
    model = mlflow.pyfunc.load_model(f"models:/{config.MODEL_NAME}@{config.CHAMPION_ALIAS}")
    expected = np.asarray(model.predict(rows[body["model"]["features"]]), dtype=float)
    np.testing.assert_allclose(got, expected, rtol=1e-9)
    assert (got > 0).all()
    np.testing.assert_allclose([p["baseline_rv"] for p in body["predictions"]], rows["rv_m"])


def test_higher_recent_vol_raises_the_forecast(client):
    calm = {**ROW, "rv_d": 0.10, "rv_w": 0.12, "rv_m": 0.14}
    stormy = {**ROW, "rv_d": 0.60, "rv_w": 0.55, "rv_m": 0.50}
    preds = client.post("/predict", json={"instances": [calm, stormy]}).json()["predictions"]
    assert preds[1]["forecast_rv"] > preds[0]["forecast_rv"]


def test_predictions_are_logged(client, db_url):
    body = client.post("/predict", json={"instances": [ROW, ROW], "source": "frontend"}).json()
    logged = _logged_rows(db_url)
    assert len(logged) == 2
    assert (logged["request_id"] == body["request_id"]).all()
    assert (logged["source"] == "frontend").all()
    assert (logged["model_version"] == body["model"]["version"]).all()
    assert logged["permno"].tolist() == [10001, 10001]
    assert str(logged["as_of_date"].iloc[0])[:10] == "2025-03-14"
    np.testing.assert_allclose(logged["rv_m"], 0.25)
    np.testing.assert_allclose(
        logged["forecast_rv"], [p["forecast_rv"] for p in body["predictions"]]
    )


def test_metrics_endpoint_exposes_counters(client):
    client.post("/predict", json={"instances": [ROW]})
    text = client.get("/metrics").text
    assert "volapi_predictions_total" in text
    assert 'route="/predict"' in text
    assert "volapi_http_request_duration_seconds_bucket" in text
    assert "volapi_model_loaded 1.0" in text


# --- Input validation ----------------------------------------------------------------
@pytest.mark.parametrize(
    "change",
    [
        {"rv_m": -0.1},  # negative vol
        {"rv_m": 25.0, "rv_w": 22.0},  # percent instead of decimal
        {"rv_d": 3.0},  # one-day move far larger than the month it belongs to
        {"rv_w": 0.9},  # week vol > sqrt(22/5) x month vol
        {"ret_m": 0.5},  # 50% monthly return with 25% annualized vol
        {"permno": 42},  # not a CRSP permno
        {"as_of_date": "not-a-date"},
        {"rv_w": "high"},
        {"surprise": 1.0},  # unknown field
    ],
)
def test_invalid_rows_are_rejected(client, db_url, change):
    resp = client.post("/predict", json={"instances": [{**ROW, **change}]})
    assert resp.status_code == 422, resp.text
    assert _logged_rows(db_url).empty


def test_missing_feature_is_rejected(client):
    row = {k: v for k, v in ROW.items() if k != "mkt_rv_w"}
    resp = client.post("/predict", json={"instances": [row]})
    assert resp.status_code == 422
    assert resp.json()["detail"][0]["loc"][-1] == "mkt_rv_w"


def test_nan_is_rejected(client):
    body = '{"instances": [{"rv_d": NaN, "rv_w": 0.2, "rv_m": 0.2, "mkt_rv_w": 0.2, '
    body += '"ret_m": 0.0, "log_volume_ratio": 0.0}]}'
    resp = client.post("/predict", content=body, headers={"Content-Type": "application/json"})
    assert resp.status_code == 422


@pytest.mark.parametrize(
    "payload",
    [
        {"instances": []},
        {"instances": [ROW] * (config.MAX_BATCH + 1)},
        {"instances": [ROW], "source": "Not Allowed!"},
        {},
    ],
)
def test_bad_requests_are_rejected(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_validator_accepts_every_real_feature_row(splits):
    """The consistency checks must never reject rows the feature pipeline produces."""
    frame = pd.concat([splits["train"], splits["val"], splits["test"]])
    records = frame[config.ALL_FEATURES].to_dict(orient="records")
    for record in records:
        FeatureRow(**record)


def test_validator_explains_inconsistency():
    with pytest.raises(ValidationError, match="rv_d=3 exceeds sqrt"):
        FeatureRow(**{**ROW, "rv_d": 3.0})


# --- Failure modes ---------------------------------------------------------------------
def test_no_champion_returns_503_then_recovers(tmp_path, db_url):
    uri = f"sqlite:///{tmp_path / 'empty.db'}"
    store = ModelStore(tracking_uri=uri, retry_seconds=0)
    with TestClient(create_app(store, PredictionLog(db_url), admin_token="")) as c:
        assert c.get("/health").json()["model_loaded"] is False
        assert c.get("/ready").status_code == 503
        resp = c.post("/predict", json={"instances": [ROW]})
        assert resp.status_code == 503 and "no sp500-vol-forecaster" in resp.json()["detail"]
        assert c.post("/model/reload").status_code == 503


def test_reload_picks_up_a_new_champion(registry, db_url):
    store = ModelStore(tracking_uri=registry)
    with TestClient(create_app(store, PredictionLog(db_url), admin_token="")) as c:
        before = c.get("/model").json()["version"]
        mlflow_client = MlflowClient(registry)
        old = mlflow_client.get_model_version(config.MODEL_NAME, before)
        # a "retrained" version: same logged model, registered again
        new = mlflow_client.create_model_version(
            config.MODEL_NAME, old.source, run_id=old.run_id, tags=old.tags
        )
        mlflow_client.set_registered_model_alias(config.MODEL_NAME, "champion", new.version)
        try:
            info = c.post("/model/reload").json()
            assert info["version"] == str(new.version) != before
            assert c.post("/predict", json={"instances": [ROW]}).json()["model"]["version"] == str(
                new.version
            )
        finally:
            mlflow_client.set_registered_model_alias(config.MODEL_NAME, "champion", before)


def test_reload_requires_admin_token_when_configured(registry, db_url):
    app = create_app(ModelStore(tracking_uri=registry), PredictionLog(db_url), admin_token="s3")
    with TestClient(app) as c:
        assert c.post("/model/reload").status_code == 401
        assert c.post("/model/reload", headers={"X-Admin-Token": "nope"}).status_code == 401
        assert c.post("/model/reload", headers={"X-Admin-Token": "s3"}).status_code == 200


def test_prediction_log_outage_does_not_fail_predictions(registry, tmp_path):
    broken = PredictionLog(f"sqlite:///{tmp_path / 'missing-dir' / 'p.db'}")
    failures = "volapi_prediction_log_failures_total"
    before = REGISTRY.get_sample_value(failures) or 0.0
    with TestClient(create_app(ModelStore(tracking_uri=registry), broken, admin_token="")) as c:
        assert c.get("/health").json()["prediction_log"] == "pending"
        resp = c.post("/predict", json={"instances": [ROW]})
        assert resp.status_code == 200
    assert REGISTRY.get_sample_value(failures) == before + 1


def test_logging_disabled_without_database_url(registry):
    app = create_app(ModelStore(tracking_uri=registry), PredictionLog(""), admin_token="")
    with TestClient(app) as c:
        assert c.get("/health").json()["prediction_log"] == "disabled"
        assert c.post("/predict", json={"instances": [ROW]}).status_code == 200


def test_prediction_log_creates_its_table_on_an_empty_database(db_url):
    log = PredictionLog(db_url)
    log.write([])  # no-op, must not touch the database
    assert log.status == "pending"
    log.ensure_schema()
    assert log.status == "ok"
    with log.engine.connect() as conn:
        assert conn.execute(select(func.count()).select_from(predictions)).scalar() == 0
