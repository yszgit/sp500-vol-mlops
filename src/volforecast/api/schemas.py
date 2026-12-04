"""Request and response models for the model API.

Input validation happens here, before anything reaches the model. Besides types and
plausible ranges, the realized-vol features are checked for internal consistency: they
are all built from the same daily squared returns (see ``features.py``), which implies
hard inequalities between them. A row that violates them cannot come from real data, so
it is rejected instead of silently producing a forecast.
"""

from __future__ import annotations

import math
from datetime import date

from pydantic import BaseModel, ConfigDict, Field, model_validator

from volforecast import config

# Upper bounds on annualized vol (decimal). rv_d is one day's |log return| x sqrt(252), so
# 25 allows a single-day move of about -79% / +380%; the averaged measures are capped at
# 1000% annualized. Anything above is a unit error (percent instead of decimal) or garbage.
MAX_RV_D = 25.0
MAX_RV = 10.0
# Consistency checks allow for rounding of hand-typed inputs
REL_TOL = 1e-3
ABS_TOL = 1e-4


class FeatureRow(BaseModel):
    """One stock on one trading day: the same features the training pipeline builds."""

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
        json_schema_extra={
            "example": {
                "permno": 14593,
                "as_of_date": "2025-06-13",
                "rv_d": 0.18,
                "rv_w": 0.22,
                "rv_m": 0.25,
                "mkt_rv_w": 0.16,
                "ret_m": 0.03,
                "log_volume_ratio": 0.1,
            }
        },
    )

    permno: int | None = Field(
        None, ge=10_000, le=99_999, description="CRSP permanent security id (optional)"
    )
    as_of_date: date | None = Field(
        None, description="Trading day t the features describe; the forecast covers t+1..t+5"
    )
    rv_d: float = Field(..., ge=0, le=MAX_RV_D, description="|log return| on day t, annualized")
    rv_w: float = Field(..., ge=0, le=MAX_RV, description="realized vol over t-4..t, annualized")
    rv_m: float = Field(..., ge=0, le=MAX_RV, description="realized vol over t-21..t, annualized")
    mkt_rv_w: float = Field(
        ..., ge=0, le=MAX_RV, description="cross-sectional mean of rv_w over index members"
    )
    ret_m: float = Field(..., ge=-3, le=3, description="sum of log returns over t-21..t")
    # +-25 still admits a zero-volume day against a ~1e10 average (log(1/1e10) = -23)
    log_volume_ratio: float = Field(
        ..., ge=-25, le=25, description="log((volume_t + 1) / (22-day avg volume + 1))"
    )

    @model_validator(mode="after")
    def _check_consistency(self) -> FeatureRow:
        # With r_i the daily log returns: rv_d^2 = 252 r_t^2, rv_w^2 = 252 mean_5(r^2),
        # rv_m^2 = 252 mean_22(r^2). The shorter window's sum of squares is part of the
        # longer one's, which gives the bounds below; Cauchy-Schwarz bounds the 22-day sum.
        bounds = [
            ("rv_d", self.rv_d, "sqrt(5) * rv_w", math.sqrt(config.WEEK) * self.rv_w),
            ("rv_d", self.rv_d, "sqrt(22) * rv_m", math.sqrt(config.MONTH) * self.rv_m),
            (
                "rv_w",
                self.rv_w,
                "sqrt(22/5) * rv_m",
                math.sqrt(config.MONTH / config.WEEK) * self.rv_m,
            ),
            (
                "|ret_m|",
                abs(self.ret_m),
                "22 * rv_m / sqrt(252)",
                config.MONTH * self.rv_m / math.sqrt(config.TRADING_DAYS),
            ),
        ]
        broken = [
            f"{name}={value:.4g} exceeds {label}={limit:.4g}"
            for name, value, label, limit in bounds
            if value > limit * (1 + REL_TOL) + ABS_TOL
        ]
        if broken:
            raise ValueError(
                "inconsistent realized-vol features (they cannot come from one return "
                "series): " + "; ".join(broken)
            )
        return self

    def model_features(self) -> dict[str, float]:
        return {name: getattr(self, name) for name in config.ALL_FEATURES}


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    instances: list[FeatureRow] = Field(..., min_length=1, max_length=config.MAX_BATCH)
    source: str = Field(
        "api",
        pattern=r"^[a-z0-9_-]{1,32}$",
        description="who sent the request (frontend, simulator, ...); stored in the log",
    )


class ModelInfo(BaseModel):
    name: str
    alias: str
    version: str
    run_id: str
    run_name: str | None = None
    model_kind: str | None = None
    features: list[str]
    loaded_at: str


class Prediction(BaseModel):
    permno: int | None
    as_of_date: date | None
    forecast_rv: float = Field(..., description="forecast annualized realized vol, t+1..t+5")
    baseline_rv: float = Field(..., description="naive random-walk forecast (rv_m)")


class PredictResponse(BaseModel):
    request_id: str
    horizon_days: int
    model: ModelInfo
    predictions: list[Prediction]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str | None
    prediction_log: str
