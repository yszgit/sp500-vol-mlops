"""Periodic monitoring of logged forecasts against the original training distribution."""

from __future__ import annotations

import argparse
import logging
import os
import time
from datetime import UTC, datetime

import numpy as np
import pandas as pd
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report
from prometheus_client import Gauge, start_http_server
from sqlalchemy import (
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    MetaData,
    String,
    Table,
    create_engine,
    select,
)
from sqlalchemy.engine import Engine

from volforecast import config
from volforecast.api.prediction_log import predictions
from volforecast.features import build_features, make_splits
from volforecast.models import evaluate
from volforecast.train import load_panel

log = logging.getLogger(__name__)
metadata = MetaData()
runs = Table(
    "monitoring_runs",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("model_version", String(16), nullable=False),
    Column("sample_size", Integer, nullable=False),
    Column("drift_share", Float),
    Column("drift_detected", Integer),
    Column("labeled_count", Integer, nullable=False),
    *[Column(name, Float) for name in ("qlike", "rmse", "mae", "r2")],
)
feature_drift = Table(
    "monitoring_feature_drift",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("run_id", Integer, ForeignKey("monitoring_runs.id"), nullable=False, index=True),
    Column("feature", String(64), nullable=False),
    Column("score", Float, nullable=False),
    Column("drifted", Integer, nullable=False),
)

DRIFT = Gauge("volmon_drift_detected", "Dataset drift flag; NaN if unavailable")
SHARE = Gauge("volmon_drift_share", "Fraction of input features with drift")
SAMPLES = Gauge("volmon_sample_size", "Number of current forecast rows")
LABELED = Gauge("volmon_labeled_count", "Number of mature matched forecasts")
SCORES = Gauge("volmon_feature_drift_score", "Evidently drift score", ["feature"])
FLAGS = Gauge("volmon_feature_drift_detected", "Feature drift flag", ["feature"])
PERFORMANCE = Gauge("volmon_performance", "Forecast performance", ["metric"])
SUCCESS = Gauge("volmon_job_success", "1 when the most recent monitoring iteration succeeded")
LAST_SUCCESS = Gauge("volmon_last_success_timestamp_seconds", "Last successful iteration")


def detect_drift(reference: pd.DataFrame, current: pd.DataFrame) -> tuple[float, bool, dict]:
    """Use PSI with threshold 0.2; flag drift when at least 4 of 6 features drift."""
    report = Report(
        metrics=[
            DataDriftPreset(
                stattest="psi",
                stattest_threshold=0.2,
                drift_share=0.6,
            )
        ]
    )
    cols = config.ALL_FEATURES
    report.run(reference_data=reference[cols], current_data=current[cols])
    metrics = report.as_dict()["metrics"]
    dataset = next(m["result"] for m in metrics if m["metric"] == "DatasetDriftMetric")
    table = next(m["result"] for m in metrics if m["metric"] == "DataDriftTable")
    details = {
        name: (
            float(table["drift_by_columns"][name]["drift_score"]),
            bool(table["drift_by_columns"][name]["drift_detected"]),
        )
        for name in cols
    }
    return float(dataset["share_of_drifted_columns"]), bool(dataset["dataset_drift"]), details


def mature_performance(current: pd.DataFrame, labels: pd.DataFrame) -> tuple[int, dict]:
    """Replay clock is the latest observed as_of_date, not wall-clock time."""
    dated = current.dropna(subset=["permno", "as_of_date"]).copy()
    if dated.empty:
        return 0, {}
    dated["as_of_date"] = pd.to_datetime(dated["as_of_date"])
    watermark = dated["as_of_date"].max()
    dated = dated.drop_duplicates(
        subset=["permno", "as_of_date"], keep="first"
    )
    joined = dated.merge(labels, on=["permno", "as_of_date"], validate="many_to_one")
    mature = joined.loc[
        (joined["target_end_date"] <= watermark)
        & joined[config.TARGET].notna()
        & np.isfinite(joined[config.TARGET])
        & np.isfinite(joined["forecast_rv"])
    ]
    if mature.empty:
        return 0, {}
    metrics = evaluate(mature[config.TARGET], mature["forecast_rv"])
    return len(mature), {k: v for k, v in metrics.items() if np.isfinite(v)}


def load_reference(synthetic: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    features = build_features(load_panel(synthetic=synthetic))
    reference = make_splits(features)["train"][config.ALL_FEATURES]
    reference = reference.sample(n=min(len(reference), 5000), random_state=42)
    labels = features.loc[
        features["isin_sp500"],
        ["permno", "date", "target_end_date", config.TARGET],
    ].rename(columns={"date": "as_of_date"})
    labels["as_of_date"] = pd.to_datetime(labels["as_of_date"])
    labels["target_end_date"] = pd.to_datetime(labels["target_end_date"])
    return reference, labels


def read_current(engine: Engine, source: str, window: int) -> pd.DataFrame:
    query = select(predictions).where(predictions.c.source == source)
    with engine.connect() as conn:
        latest = conn.execute(query.order_by(predictions.c.id.desc()).limit(1)).first()
        if latest is None:
            return pd.DataFrame()
        query = query.where(
            predictions.c.model_version == latest.model_version,
            predictions.c.run_id == latest.run_id,
        )
        return pd.read_sql(query.order_by(predictions.c.id.desc()).limit(window), conn)


def clear_metrics() -> None:
    for metric in (DRIFT, SHARE, SAMPLES, LABELED):
        metric.set(float("nan"))
    for feature in config.ALL_FEATURES:
        SCORES.labels(feature).set(float("nan"))
        FLAGS.labels(feature).set(float("nan"))
    for name in ("qlike", "rmse", "mae", "r2"):
        PERFORMANCE.labels(name).set(float("nan"))


def run_once(
    engine: Engine,
    reference: pd.DataFrame,
    labels: pd.DataFrame,
    source: str,
    window: int,
    min_rows: int,
    performance_window: int = 10000,
) -> None:
    history = read_current(engine, source, max(window, performance_window))
    current = history.head(window)
    clear_metrics()
    SAMPLES.set(len(current))
    if current.empty:
        return
    count, performance = mature_performance(history.head(performance_window), labels)
    share, detected, details = None, None, {}
    if len(current) >= min_rows and len(reference) >= min_rows:
        share, detected, details = detect_drift(reference, current)
    with engine.begin() as conn:
        result = conn.execute(
            runs.insert().values(
                created_at=datetime.now(UTC),
                model_version=str(current.iloc[0]["model_version"]),
                sample_size=len(current),
                drift_share=share,
                drift_detected=None if detected is None else int(detected),
                labeled_count=count,
                **performance,
            )
        )
        if details:
            conn.execute(
                feature_drift.insert(),
                [
                    {
                        "run_id": result.inserted_primary_key[0],
                        "feature": name,
                        "score": score,
                        "drifted": int(flag),
                    }
                    for name, (score, flag) in details.items()
                ],
            )
    LABELED.set(count)
    if detected is not None:
        DRIFT.set(int(detected))
        SHARE.set(share)
    for name, (score, flag) in details.items():
        SCORES.labels(name).set(score)
        FLAGS.labels(name).set(int(flag))
    for name, value in performance.items():
        PERFORMANCE.labels(name).set(value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    engine = create_engine(config.DATABASE_URL, pool_pre_ping=True)
    window = int(os.getenv("MONITOR_WINDOW", "1000"))
    min_rows = int(os.getenv("MONITOR_MIN_ROWS", "100"))
    performance_window = int(os.getenv("MONITOR_PERFORMANCE_WINDOW", "10000"))
    interval = int(os.getenv("MONITOR_INTERVAL_SECONDS", "60"))
    source = os.getenv("MONITOR_SOURCE", "simulator")
    if not 2 <= min_rows <= window or interval < 1 or performance_window < 2:
        raise ValueError(
            "Require 2 <= min_rows <= window and performance window >= 2 and positive interval"
        )
    synthetic = args.synthetic or os.getenv("MONITOR_SYNTHETIC", "false").lower() == "true"
    clear_metrics()
    if not args.once:
        start_http_server(9101)
    reference = labels = None
    while True:
        try:
            if reference is None:
                reference, labels = load_reference(synthetic)
            metadata.create_all(engine)
            run_once(engine, reference, labels, source, window, min_rows, performance_window)
            SUCCESS.set(1)
            LAST_SUCCESS.set(time.time())
        except Exception:
            clear_metrics()
            SUCCESS.set(0)
            log.exception("Monitoring iteration failed")
            if args.once:
                raise
        if args.once:
            break
        time.sleep(interval)


if __name__ == "__main__":
    main()
