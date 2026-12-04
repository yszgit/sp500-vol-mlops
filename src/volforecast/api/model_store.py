"""Loads the ``@champion`` model from the MLflow registry and keeps it in memory.

The alias is resolved to a concrete version first and that exact version is loaded, so the
version the API reports is always the one that produced the forecast, even if the alias
moves while a reload is in progress. A failed load keeps the previous model serving.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from datetime import UTC, datetime

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient

from volforecast import config

log = logging.getLogger(__name__)


class ModelNotReadyError(RuntimeError):
    """No champion model is loaded (none registered yet, or MLflow unreachable)."""


@dataclass(frozen=True)
class LoadedModel:
    model: mlflow.pyfunc.PyFuncModel
    name: str
    alias: str
    version: str
    run_id: str
    run_name: str | None
    model_kind: str | None
    features: list[str]
    loaded_at: str

    def predict(self, frame: pd.DataFrame):
        return self.model.predict(frame[self.features])

    def info(self) -> dict:
        return {
            "name": self.name,
            "alias": self.alias,
            "version": self.version,
            "run_id": self.run_id,
            "run_name": self.run_name,
            "model_kind": self.model_kind,
            "features": self.features,
            "loaded_at": self.loaded_at,
        }


class ModelStore:
    def __init__(
        self,
        tracking_uri: str | None = None,
        model_name: str = config.MODEL_NAME,
        alias: str = config.CHAMPION_ALIAS,
        retry_seconds: float = 10.0,
    ):
        self.tracking_uri = tracking_uri or config.MLFLOW_TRACKING_URI
        self.model_name = model_name
        self.alias = alias
        self.retry_seconds = retry_seconds
        self._current: LoadedModel | None = None
        self._lock = threading.Lock()
        self._last_attempt = float("-inf")
        self.last_error: str | None = None

    @property
    def current(self) -> LoadedModel | None:
        return self._current

    def load(self) -> LoadedModel:
        """Resolve the alias and load that version. Raises if it can't; keeps the old model."""
        with self._lock:
            self._last_attempt = time.monotonic()
            try:
                client = MlflowClient(tracking_uri=self.tracking_uri)
                mv = client.get_model_version_by_alias(self.model_name, self.alias)
                current = self._current
                if current is not None and current.version == str(mv.version):
                    return current  # already serving this version
                mlflow.set_tracking_uri(self.tracking_uri)
                model = mlflow.pyfunc.load_model(f"models:/{self.model_name}/{mv.version}")
                schema = model.metadata.get_input_schema()
                features = schema.input_names() if schema else list(config.ALL_FEATURES)
                unknown = set(features) - set(config.ALL_FEATURES)
                if unknown:
                    raise ValueError(f"model expects features the API doesn't know: {unknown}")
                tags = mv.tags or {}
                loaded = LoadedModel(
                    model=model,
                    name=self.model_name,
                    alias=self.alias,
                    version=str(mv.version),
                    run_id=mv.run_id,
                    run_name=tags.get("run_name"),
                    model_kind=tags.get("model_kind"),
                    features=list(features),
                    loaded_at=datetime.now(UTC).isoformat(timespec="seconds"),
                )
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
                log.warning("Could not load %s@%s: %s", self.model_name, self.alias, exc)
                raise
            self._current = loaded
            self.last_error = None
            log.info(
                "Serving %s v%s (%s) as @%s",
                loaded.name,
                loaded.version,
                loaded.run_name,
                loaded.alias,
            )
            return loaded

    def get(self) -> LoadedModel:
        """Current model; if none is loaded yet, retry the load at most every retry_seconds."""
        if self._current is not None:
            return self._current
        if time.monotonic() - self._last_attempt >= self.retry_seconds:
            try:
                return self.load()
            except Exception:
                pass
        raise ModelNotReadyError(
            f"no {self.model_name}@{self.alias} model loaded"
            + (f" ({self.last_error})" if self.last_error else "")
        )
