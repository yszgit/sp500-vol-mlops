"""Frontend (Flask): a form that sends one stock-day to the model API and explains the result.

    flask --app volforecast.frontend.app run --port 8080           # development
    gunicorn -b 0.0.0.0:8080 "volforecast.frontend.app:create_app()"  # container

The frontend holds no model: every forecast comes from ``POST /predict`` on the API
(``API_URL``), tagged ``source="frontend"`` in the prediction log.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import httpx
from flask import Flask, render_template, request

from volforecast import config

# Feature inputs shown on the form: (field, label, help text)
FIELDS: list[tuple[str, str, str]] = [
    ("rv_d", "Daily realized vol", "|log return| on day t, annualized"),
    ("rv_w", "Weekly realized vol", "last 5 trading days, annualized"),
    ("rv_m", "Monthly realized vol", "last 22 trading days, annualized"),
    ("mkt_rv_w", "Market weekly vol", "average weekly vol across the index"),
    ("ret_m", "Past-month return", "sum of daily log returns, last 22 days"),
    ("log_volume_ratio", "Abnormal volume", "log(volume today / 22-day average)"),
]

# Example inputs (internally consistent, see the API's validation rules)
PRESETS: dict[str, dict[str, float]] = {
    "calm": {
        "rv_d": 0.08,
        "rv_w": 0.10,
        "rv_m": 0.12,
        "mkt_rv_w": 0.10,
        "ret_m": 0.02,
        "log_volume_ratio": -0.1,
    },
    "typical": {
        "rv_d": 0.18,
        "rv_w": 0.22,
        "rv_m": 0.25,
        "mkt_rv_w": 0.16,
        "ret_m": 0.03,
        "log_volume_ratio": 0.1,
    },
    "turbulent": {
        "rv_d": 0.90,
        "rv_w": 0.75,
        "rv_m": 0.60,
        "mkt_rv_w": 0.45,
        "ret_m": -0.25,
        "log_volume_ratio": 0.8,
    },
}


@dataclass
class Result:
    forecast_rv: float
    baseline_rv: float
    model: dict
    request_id: str
    as_of_date: str | None

    @property
    def vs_baseline(self) -> float:
        return self.forecast_rv / self.baseline_rv - 1 if self.baseline_rv > 0 else math.nan

    @property
    def weekly_move(self) -> float:
        """One-standard-deviation move over the forecast horizon implied by the forecast."""
        return self.forecast_rv * math.sqrt(config.HORIZON / config.TRADING_DAYS)


def _parse_form(form) -> tuple[dict, dict[str, str]]:
    """Form strings -> API instance. Returns (instance, per-field errors)."""
    instance: dict = {}
    errors: dict[str, str] = {}
    for name, _, _ in FIELDS:
        raw = form.get(name, "").strip()
        try:
            instance[name] = float(raw)
        except ValueError:
            errors[name] = "enter a number" if raw else "required"
    permno = form.get("permno", "").strip()
    if permno:
        try:
            instance["permno"] = int(permno)
        except ValueError:
            errors["permno"] = "a whole number, e.g. 14593"
    if form.get("as_of_date", "").strip():
        instance["as_of_date"] = form["as_of_date"].strip()
    return instance, errors


def _api_errors(detail) -> tuple[dict[str, str], list[str]]:
    """Map FastAPI 422 details to form fields; row-level errors become general messages."""
    field_errors: dict[str, str] = {}
    general: list[str] = []
    for err in detail if isinstance(detail, list) else [{"msg": str(detail)}]:
        loc = err.get("loc", [])
        msg = str(err.get("msg", "invalid value")).removeprefix("Value error, ")
        # loc looks like ["body", "instances", 0, "rv_m"]; a row-level check ends at the index
        if loc and isinstance(loc[-1], str) and loc[-1] not in {"body", "instances"}:
            field_errors[loc[-1]] = msg
        else:
            general.append(msg)
    return field_errors, general


def create_app(api: httpx.Client | None = None, api_url: str | None = None) -> Flask:
    """``api`` can be any httpx-compatible client (tests pass FastAPI's TestClient)."""
    app = Flask(__name__)
    api_url = api_url or config.API_URL
    # Fail fast when the API is down (connect), allow time for large batches (read)
    client = api or httpx.Client(base_url=api_url, timeout=httpx.Timeout(10.0, connect=3.0))
    app.config["API_URL"] = api_url

    def model_status() -> tuple[dict | None, str | None]:
        try:
            resp = client.get("/model")
        except httpx.HTTPError:
            return None, f"The model API at {api_url} is not reachable."
        if resp.status_code == 200:
            return resp.json(), None
        if resp.status_code == 503:
            return None, "The API is up but no champion model is registered yet."
        return None, f"The model API answered {resp.status_code}."

    @app.get("/healthz")
    def healthz():
        return {"status": "ok"}

    @app.route("/", methods=["GET", "POST"])
    def index():
        values = {k: str(v) for k, v in PRESETS["typical"].items()}
        field_errors: dict[str, str] = {}
        general: list[str] = []
        result: Result | None = None

        if request.method == "POST":
            values = {k: v for k, v in request.form.items()}
            instance, field_errors = _parse_form(request.form)
            if not field_errors:
                result, field_errors, general = _forecast(client, instance)

        model, api_problem = model_status()
        return render_template(
            "index.html",
            fields=FIELDS,
            presets=PRESETS,
            values=values,
            field_errors=field_errors,
            general_errors=general,
            result=result,
            model=model,
            api_problem=api_problem,
            horizon=config.HORIZON,
        ), (422 if (field_errors or general) else 200)

    return app


def _forecast(client, instance: dict) -> tuple[Result | None, dict[str, str], list[str]]:
    try:
        resp = client.post("/predict", json={"instances": [instance], "source": "frontend"})
    except httpx.HTTPError as exc:
        return None, {}, [f"Could not reach the model API ({type(exc).__name__})."]
    if resp.status_code == 422:
        field_errors, general = _api_errors(resp.json().get("detail"))
        return None, field_errors, general
    if resp.status_code != 200:
        try:
            detail = resp.json().get("detail", resp.text)
        except ValueError:
            detail = resp.text
        return None, {}, [f"The model API answered {resp.status_code}: {detail}"]
    body = resp.json()
    pred = body["predictions"][0]
    return (
        Result(
            forecast_rv=pred["forecast_rv"],
            baseline_rv=pred["baseline_rv"],
            model=body["model"],
            request_id=body["request_id"],
            as_of_date=pred.get("as_of_date"),
        ),
        {},
        [],
    )
