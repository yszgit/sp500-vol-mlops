"""Deterministic drift and label-availability checks."""

import numpy as np
import pandas as pd

from volforecast import config
from volforecast.monitoring.job import detect_drift, mature_performance


def test_detects_shift_but_not_identical_data():
    rng = np.random.default_rng(42)
    reference = pd.DataFrame(
        rng.normal(size=(500, len(config.ALL_FEATURES))), columns=config.ALL_FEATURES
    )
    share, flag, details = detect_drift(reference, reference.copy())
    assert share == 0
    assert not flag
    assert set(details) == set(config.ALL_FEATURES)
    shifted = reference + 5
    share, flag, details = detect_drift(reference, shifted)
    assert share == 1
    assert flag
    assert all(drifted for _, drifted in details.values())


def test_performance_excludes_unmatured_labels():
    current = pd.DataFrame(
        {
            "permno": [1, 1, 1],
            "as_of_date": ["2025-01-02", "2025-01-09", "2025-01-10"],
            "forecast_rv": [0.2, 0.5, 0.9],
        }
    )
    labels = pd.DataFrame(
        {
            "permno": [1, 1, 1],
            "as_of_date": pd.to_datetime(current["as_of_date"]),
            "target_end_date": pd.to_datetime(["2025-01-09", "2025-01-16", "2025-01-17"]),
            config.TARGET: [0.2, 0.3, 0.4],
        }
    )
    count, metrics = mature_performance(current, labels)
    assert count == 1
    assert metrics["rmse"] == 0
    assert metrics["qlike"] == 0
    assert "r2" not in metrics


def test_monitoring_writes_database_metrics():
    from sqlalchemy import create_engine, select

    from volforecast.api.prediction_log import PredictionLog, build_rows
    from volforecast.monitoring.job import feature_drift, metadata, run_once, runs

    engine = create_engine("sqlite://")
    prediction_log = PredictionLog("")
    prediction_log.engine = engine
    reference = pd.DataFrame(
        np.random.default_rng(7).normal(size=(100, len(config.ALL_FEATURES))),
        columns=config.ALL_FEATURES,
    )
    rows = (reference + 10).to_dict("records")
    prediction_log.write(
        build_rows(
            "request1",
            "simulator",
            {"name": "test", "version": "1", "run_id": "run1"},
            rows,
            [0.4] * len(rows),
        )
    )
    metadata.create_all(engine)
    labels = pd.DataFrame(columns=["permno", "as_of_date", "target_end_date", config.TARGET])
    run_once(engine, reference, labels, "simulator", 100, 50)
    with engine.connect() as conn:
        result = conn.execute(select(runs)).one()
        assert result.drift_detected == 1
        assert result.sample_size == 100
        assert result.labeled_count == 0
        assert result.rmse is None
        features = conn.execute(select(feature_drift)).all()
        assert len(features) == len(config.ALL_FEATURES)
        assert all(row.drifted == 1 for row in features)


def test_performance_deduplicates_predictions():
    current = pd.DataFrame(
        {
            "permno": [1, 1, 1],
            "as_of_date": ["2025-01-02", "2025-01-02", "2025-01-10"],
            "forecast_rv": [0.2, 0.8, 0.9],
        }
    )
    labels = pd.DataFrame(
        {
            "permno": [1],
            "as_of_date": pd.to_datetime(["2025-01-02"]),
            "target_end_date": pd.to_datetime(["2025-01-09"]),
            config.TARGET: [0.2],
        }
    )
    count, metrics = mature_performance(current, labels)
    assert count == 1
    assert metrics["rmse"] == 0
