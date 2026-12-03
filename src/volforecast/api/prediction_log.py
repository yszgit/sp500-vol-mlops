"""Prediction log: every served forecast becomes one row in the ``predictions`` table.

This table is the hand-off to monitoring: the Evidently job reads the logged features for
data drift, and once t+5 has passed it joins ``(permno, as_of_date)`` to the realized
volatility to track forecast error. Columns are flat (one per feature) so they can be read
straight into a DataFrame.

The API creates the table if it doesn't exist, so it works on an empty database; the
monitoring schema can add its own tables next to it.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime

from sqlalchemy import (
    BigInteger,
    Column,
    Date,
    DateTime,
    Float,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    create_engine,
    insert,
)
from sqlalchemy.engine import Engine

from volforecast import config

log = logging.getLogger(__name__)

metadata = MetaData()

predictions = Table(
    "predictions",
    metadata,
    Column("id", BigInteger().with_variant(Integer, "sqlite"), primary_key=True),
    Column("request_id", String(36), nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("source", String(32), nullable=False),
    Column("model_name", String(128), nullable=False),
    Column("model_version", String(16), nullable=False),
    Column("run_id", String(64), nullable=False),
    Column("permno", Integer),
    Column("as_of_date", Date),
    *[Column(name, Float, nullable=False) for name in config.ALL_FEATURES],
    Column("forecast_rv", Float, nullable=False),
    Index("ix_predictions_created_at", "created_at"),
    Index("ix_predictions_permno_date", "permno", "as_of_date"),
)


class PredictionLog:
    """Writes prediction rows; ``enabled`` is False when no database URL is configured."""

    def __init__(self, url: str | None = None):
        self.url = config.DATABASE_URL if url is None else url
        self.engine: Engine | None = (
            create_engine(self.url, pool_pre_ping=True, future=True) if self.url else None
        )
        self._schema_ready = False

    @property
    def enabled(self) -> bool:
        return self.engine is not None

    @property
    def status(self) -> str:
        if not self.enabled:
            return "disabled"
        return "ok" if self._schema_ready else "pending"

    def ensure_schema(self) -> None:
        if self.engine is not None and not self._schema_ready:
            metadata.create_all(self.engine)  # CREATE TABLE IF NOT EXISTS
            self._schema_ready = True

    def write(self, rows: list[dict]) -> None:
        """Insert rows in one transaction. Raises on failure (the caller counts it)."""
        if self.engine is None or not rows:
            return
        self.ensure_schema()
        with self.engine.begin() as conn:
            conn.execute(insert(predictions), rows)

    def dispose(self) -> None:
        if self.engine is not None:
            self.engine.dispose()


def build_rows(
    request_id: str,
    source: str,
    model_info: dict,
    instances: list[dict],
    forecasts: list[float],
) -> list[dict]:
    now = datetime.now(UTC)
    return [
        {
            "request_id": request_id,
            "created_at": now,
            "source": source,
            "model_name": model_info["name"],
            "model_version": model_info["version"],
            "run_id": model_info["run_id"],
            "permno": row.get("permno"),
            "as_of_date": row.get("as_of_date"),
            **{name: row[name] for name in config.ALL_FEATURES},
            "forecast_rv": forecast,
        }
        for row, forecast in zip(instances, forecasts, strict=True)
    ]
