# S&P 500 Volatility Forecasting: an end-to-end MLOps system

[![CI](https://github.com/yszgit/sp500-vol-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/yszgit/sp500-vol-mlops/actions/workflows/ci.yml)
[![CD](https://github.com/yszgit/sp500-vol-mlops/actions/workflows/cd.yml/badge.svg)](https://github.com/yszgit/sp500-vol-mlops/actions/workflows/cd.yml)

INSY 684 group project (McGill, Fall 2026). The focus is MLOps: a reproducible training
pipeline, experiment tracking, a model registry, containerized serving, monitoring and CI/CD.

## Problem

**Forecast each S&P 500 stock's realized volatility over the next trading week.**
Volatility forecasts drive risk limits, position sizing, Value-at-Risk and option pricing,
and volatility (unlike returns) is genuinely predictable because it clusters: calm weeks
follow calm weeks and turbulent weeks follow turbulent ones.

| | |
|---|---|
| **Unit** | one stock on one trading day *t* (only while the stock is in the S&P 500 on day *t*) |
| **Target** | `target_rv`: annualized realized volatility over days *t+1 … t+5* |
| **Features** | daily, weekly and monthly realized vol (`rv_d`, `rv_w`, `rv_m`, the HAR-RV model of Corsi 2009), market-wide weekly vol (`mkt_rv_w`), past-month return (`ret_m`, leverage effect), abnormal volume (`log_volume_ratio`) |
| **Baseline** | naive random walk: next week's vol = trailing 22-day vol (`rv_m`) |
| **Metrics** | QLIKE (standard loss for volatility forecasts, used for model selection), RMSE, MAE, R² |
| **Splits** | 2019 warm-up (feature windows only) · train 2020–2023 · validation 2024 · test 2025 |

**Data.** Daily CRSP stock file (`crsp.dsf_v2`) and point-in-time S&P 500 membership
(`crsp.dsp500list_v2`) from WRDS. Using point-in-time membership, including stocks later
removed from the index, avoids survivorship bias. Labels whose 5-day window crosses into
the next split are purged so nothing leaks from validation/test into training.
CRSP data is licensed, so it is **never committed**; CI and tests use a synthetic panel
with the same schema (one-factor GARCH(1,1) returns, `volforecast.synthetic`).

## Architecture

Every box in the diagram is implemented.

```mermaid
flowchart LR
    subgraph DATA["Data"]
        WRDS[("WRDS / CRSP")]
        ING["Ingestion<br/>volforecast.ingest"]
        PANEL[("Daily panel<br/>parquet, git-ignored")]
    end

    subgraph TRAIN["Training pipeline (Prefect flow)"]
        VALID["Validate data"]
        FEAT["HAR features + target"]
        FIT["Train candidates<br/>naive, HAR, Ridge, GBM"]
        GATE{"Beats naive<br/>baseline?"}
    end

    subgraph MLF["MLflow server"]
        TRACK["Experiment tracking"]
        REG[("Model registry<br/>sp500-vol-forecaster@champion")]
    end

    subgraph SERVE["Serving"]
        API["Model API, FastAPI<br/>/predict, /model, /metrics"]
        FE["Frontend, Flask"]
    end

    USER(("User"))
    SIM["Traffic simulator<br/>with drift switch"]

    subgraph MON["Monitoring"]
        PG[("PostgreSQL<br/>prediction log + drift metrics")]
        EVI["Evidently job"]
        PROM["Prometheus"]
        GRAF["Grafana<br/>dashboards + alerts"]
    end

    subgraph GH["GitHub"]
        CI["Actions CI<br/>ruff + pytest"]
        CD["Actions CD<br/>build, smoke test, push images"]
        GHCR[("GHCR")]
    end

    WRDS --> ING --> PANEL --> VALID --> FEAT --> FIT
    FIT -->|params, metrics, models| TRACK
    FIT --> GATE -->|yes| REG
    REG -->|load @champion| API
    USER -->|fills form| FE
    FE -->|POST /predict| API
    API -->|forecast| FE
    SIM -->|unseen or drifted requests| API
    API -->|log predictions| PG
    PG --> EVI -->|drift + performance metrics| PG
    API -->|/metrics| PROM
    PROM --> GRAF
    EVI --> PROM
    GRAF -.->|drift alert triggers retraining| VALID
    REG -.->|POST /model/reload after retraining| API
    CI -->|on merge to main| CD --> GHCR
```

## Repository layout

```
├── src/volforecast/         Python package (shared by training, API and tests)
│   ├── config.py            study period, splits, feature lists, MLflow names
│   ├── ingest.py            WRDS/CRSP download -> point-in-time daily panel
│   ├── synthetic.py         synthetic panel with the CRSP schema (CI + demos)
│   ├── validation.py        data validation checks
│   ├── features.py          HAR features, forward target, purged splits
│   ├── models.py            model zoo, metrics, MLflow candidates
│   ├── train.py             training pipeline: MLflow tracking + registry
│   ├── flow.py              Prefect flow: train, register, reload the API
│   ├── webhook.py           receives the Grafana drift alert and starts the flow
│   ├── simulator.py         replay test data through the API with optional drift
│   ├── monitoring/job.py    Evidently drift + delayed-label performance worker
│   └── api/                 model API (FastAPI)
│       ├── app.py           endpoints, request metrics, background prediction logging
│       ├── schemas.py       request/response models and input validation
│       ├── model_store.py   loads @champion from the registry, hot reload
│       ├── prediction_log.py `predictions` table (Postgres) written on every forecast
│       └── metrics.py       Prometheus metrics served on /metrics
│   └── frontend/            Flask frontend: form -> POST /predict, explains the forecast
├── tests/                   pytest suite (runs in CI on synthetic data)
├── docker/mlflow/           MLflow tracking server image
├── docker/api/              model API image
├── docker/frontend/         frontend image (Flask + gunicorn, no ML stack)
├── docker/simulator/        traffic simulator image
├── docker/prefect/          Prefect server + training flow + drift webhook image
├── docker/monitoring/       Evidently monitoring worker image
├── docker/prometheus/       Prometheus scrape config
├── docker/grafana/          Grafana datasource, dashboard and drift alert as code
├── docker-compose.yml       local stack: MLflow, Postgres, API, frontend, Prefect; simulator and monitoring profiles
├── docker-compose.ghcr.yml  override: run the stack from the images published to GHCR
├── .github/workflows/ci.yml lint + tests on every push and PR, API container integration test
├── .github/workflows/cd.yml build, smoke-test and publish the images to GHCR
└── data/raw/                local data only (git-ignored)
```

## Local setup

Prerequisites: [Docker Desktop](https://www.docker.com/products/docker-desktop/),
Python 3.11+ and Git.

```bash
git clone https://github.com/yszgit/sp500-vol-mlops.git
cd sp500-vol-mlops

python -m venv .venv
# Windows (PowerShell):  .venv\Scripts\Activate.ps1
# macOS / Linux:         source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env          # Windows: copy .env.example .env
```

### 1. Start the stack

```bash
docker compose up -d --build  # MLflow :5000, API :8000/docs, frontend http://localhost:8080
```

Or skip the local build and run the images that CD published from `main`
(see [Continuous delivery](#continuous-delivery)):

```bash
docker compose -f docker-compose.yml -f docker-compose.ghcr.yml pull
docker compose -f docker-compose.yml -f docker-compose.ghcr.yml up -d
```

### 2. Get the data

Either pull the real panel from WRDS (needs a WRDS account with CRSP access):

```bash
pip install -e ".[ingest]"
python -m volforecast.ingest --username <wrds_user> --out data/raw/sp500_panel.parquet
```

or copy the team's existing `sp500_panel.parquet` export into `data/raw/`. To try the
pipeline without WRDS at all, use `--synthetic` in the next step.

### 3. Train, track and register

```bash
python -m volforecast.train                 # real data from data/raw/sp500_panel.parquet
python -m volforecast.train --synthetic     # synthetic data, no WRDS needed
```

Each candidate model becomes one MLflow run in the `sp500-volatility` experiment with its
parameters, train/validation metrics and the fitted model. The best model on validation
QLIKE is registered as **`sp500-vol-forecaster`** with the alias **`@champion`**, but only
if it beats the naive baseline. Its test-year (2025) metrics are logged to the same run.

### 4. Serve forecasts

The API container (started in step 1) loads `@champion` at startup. If you registered the
champion after the stack came up, tell it to pick it up, then ask for a forecast:

```bash
curl -X POST http://localhost:8000/model/reload
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "instances": [{"permno": 14593, "as_of_date": "2025-06-13", "rv_d": 0.18, "rv_w": 0.22,
                 "rv_m": 0.25, "mkt_rv_w": 0.16, "ret_m": 0.03, "log_volume_ratio": 0.1}]}'
```

Interactive docs (try every endpoint from the browser): http://localhost:8000/docs.
Or open the **frontend** at http://localhost:8080: pick an example (calm, typical,
turbulent) or type the features, and it shows the forecast, the implied ±1σ move over the
week, and how it compares with the naive baseline.

### Teardown

```bash
docker compose down           # stop containers, keep MLflow data and the prediction log
docker compose down -v        # also delete the MLflow database, artifacts and prediction log
```

## Model API

FastAPI service in `volforecast.api`, image `docker/api/Dockerfile`, port 8000.

| Endpoint | What it does |
|---|---|
| `POST /predict` | forecasts for 1–1,000 feature rows; body `{"instances": [...], "source": "frontend"}` |
| `GET /model` | the model being served: registry version, run id and name, model kind, input features |
| `POST /model/reload` | re-resolves `@champion` and swaps it in; the old model keeps serving if the load fails. Needs header `X-Admin-Token` when `ADMIN_TOKEN` is set |
| `GET /health` | liveness (always 200): `ok`, or `degraded` while no model is loaded |
| `GET /ready` | 200 once a model is loaded, 503 before |
| `GET /metrics` | Prometheus metrics |

**Loading.** The alias is resolved to a concrete version and that version is loaded, so the
version in every response (and in the log) is the one that produced the forecast. The API
starts even if no champion exists yet: `/predict` returns 503 with the reason and retries the
load every 10 s. After the retraining flow registers a new champion it calls
`POST /model/reload`.

**Input validation.** Every row needs the six features of the training pipeline (all of them,
even if the champion uses only the HAR three, so the prediction log always has the full
feature set for drift monitoring); `permno` and `as_of_date` are optional. Requests are
rejected with 422 if a field is missing, unknown, non-numeric, NaN/inf or out of range
(vols in decimals: `rv_m = 25` is read as 2,500% and rejected), or if the vol features are
**internally inconsistent**. Since `rv_d`, `rv_w` and `rv_m` are built from the same squared
daily returns, any real row satisfies

$$rv_d \le \sqrt{5}\,rv_w,\quad rv_d \le \sqrt{22}\,rv_m,\quad rv_w \le \sqrt{22/5}\,rv_m,\quad
|ret_m| \le 22\,rv_m/\sqrt{252}$$

(the last by Cauchy–Schwarz). A test checks that every row the feature pipeline produces
passes these checks.

**Prediction log.** After the response is sent, each forecast is written as one row of the
`predictions` table in Postgres (created by the API if missing). A database outage never fails
a prediction; it increments `volapi_prediction_log_failures_total` instead.

| Column | |
|---|---|
| `id`, `request_id`, `created_at` | row id, one UUID per request (returned in the response), UTC timestamp |
| `source` | sender, e.g. `frontend`, `simulator` |
| `model_name`, `model_version`, `run_id` | the exact registry version that made the forecast |
| `permno`, `as_of_date` | stock and day *t* (nullable); join to realized vol over *t+1…t+5* for performance monitoring |
| `rv_d`, `rv_w`, `rv_m`, `mkt_rv_w`, `ret_m`, `log_volume_ratio` | inputs, for data drift |
| `forecast_rv` | forecast annualized realized vol |

**Metrics** on `/metrics` (all prefixed `volapi_`): `http_requests_total{method,route,status}`,
`http_request_duration_seconds{method,route}`, `http_exceptions_total`,
`predictions_total{model_version,source}`, `predict_batch_size`, `forecast_rv` (histogram of
forecasts), `validation_errors_total`, `model_loaded`, `model_info{model_version,run_name}`,
`model_reloads_total{outcome}`, `prediction_log_rows_total`, `prediction_log_failures_total`.

## Traffic simulator

The simulator (`volforecast.simulator`) replays held-out 2025 observations
through the model API in chronological order, one trading day at a time.
It supports normal traffic and artificial feature drift.

### Local execution

With the API running and a champion model registered:

```bash
pip install -e ".[simulator]"

# Normal traffic
python -m volforecast.simulator --synthetic

# Drifted traffic
python -m volforecast.simulator --synthetic --drift
```

### Docker execution

```bash
# Normal traffic
docker compose run --rm simulator --synthetic

# Drifted traffic
docker compose run --rm simulator --synthetic --drift
```

The simulator uses an optional Compose profile and runs on demand.
It exits automatically after replaying the selected observations.

### Example: normal traffic followed by drift

```bash
docker compose run --rm simulator --synthetic --start-date 2025-01-01 --end-date 2025-03-31
docker compose run --rm simulator --synthetic --drift --start-date 2025-04-01 --end-date 2025-06-30
```

### Configuration

| Argument | Description | Default |
|---|---|---|
| `--synthetic` | Use synthetic demo data | Disabled locally; enabled by Dockerfile CMD |
| `--data-path` | Path to the real parquet dataset | Configured data path |
| `--api-url` | Model API address | Configured API URL |
| `--drift` | Enable artificial feature drift | Disabled |
| `--drift-factor` | Feature multiplier | 2.0 |
| `--interval` | Seconds between replayed trading days | 1.0 |
| `--start-date` | First replay date (inclusive) | Start of test period |
| `--end-date` | Last replay date (inclusive) | End of test period |

### Implementation

- Reuses the existing training data preparation pipeline.
- Replays the held-out test split chronologically.
- Respects the API's maximum batch size of 1,000 observations.
- Preserves stock identifiers and observation dates.
- Sends predictions through the API with `source="simulator"`.
- Injects drift by scaling volatility and monthly return features,
  while leaving `log_volume_ratio` unchanged.

Artificial drift is intended to test input drift detection. The original
outcome labels do not represent the artificially modified market conditions,
so performance metrics on drifted observations must be interpreted with caution.

## Tests and linting

```bash
ruff check . && ruff format --check .
pytest -v
```

| Test file | What it checks |
|---|---|
| `test_validation.py` | required columns present, no duplicates, impossible returns/volume rejected, no missing target |
| `test_features.py` | known input gives the expected features, target looks forward only, no look-ahead, inclusive point-in-time membership, purged split boundaries |
| `test_models.py` | models beat the naive baseline, forecasts positive and in a sane range, higher recent vol raises the forecast |
| `test_training_pipeline.py` | every model saves and reloads; a full run logs to MLflow and registers a loadable `@champion` |
| `test_api.py` | API in process against a freshly trained champion: forecasts equal the registry model's, predictions logged, 422 on invalid or inconsistent input, 503 without a champion, hot reload, admin token, metrics, a database outage doesn't fail predictions |
| `test_frontend.py` | frontend in process against the real API: the form shows the served model and the API's forecast, bad input is reported on the form (both its own checks and the API's 422s), API down / no champion reported instead of crashing |
| `test_cd.py` | every `docker/<name>/Dockerfile` is built and published by the CD workflow the same way compose builds it, and the GHCR override runs exactly those images |
| `test_flow.py` | the Prefect flow trains, then reloads the API; a failed training run fails the flow; `TRAIN_SYNTHETIC` picks synthetic or real data |
| `test_webhook.py` | the drift webhook starts training on an alert, answers `training_already_running` while a run is in progress, and releases the lock after a failed run |
| `test_monitoring.py` | identical vs shifted feature distributions, delayed target availability, database metric writes |
| `test_simulator.py` | test split and chronological ordering, drift injection, original data preservation, API payload structure, HTTP requests and errors, daily replay and maximum batch size |
| `test_api_container.py` | integration test against the running containers (CI job `api-integration`): champion loaded, `/predict` works and rows land in Postgres, invalid input rejected, metrics exposed, the frontend container gets a forecast from the API container |

`test_api_container.py` is skipped unless `VOLFORECAST_API_URL` is set. To run it locally:

```bash
docker compose up -d --build --wait
python -m volforecast.train --synthetic && curl -X POST localhost:8000/model/reload
export VOLFORECAST_API_URL=http://localhost:8000
export VOLFORECAST_DATABASE_URL=postgresql+psycopg://volforecast:volforecast@localhost:5432/volforecast
export VOLFORECAST_FRONTEND_URL=http://localhost:8080
pytest -m integration -v
```

## Continuous delivery

`.github/workflows/cd.yml` turns every merge into `main` into published Docker images on
GitHub Container Registry:

| Image | Built from |
|---|---|
| `ghcr.io/yszgit/sp500-vol-mlflow` | `docker/mlflow/Dockerfile` |
| `ghcr.io/yszgit/sp500-vol-api` | `docker/api/Dockerfile` |
| `ghcr.io/yszgit/sp500-vol-frontend` | `docker/frontend/Dockerfile` |
| `ghcr.io/yszgit/sp500-vol-monitoring` | `docker/monitoring/Dockerfile` |
| `ghcr.io/yszgit/sp500-vol-prefect` | `docker/prefect/Dockerfile` |
| `ghcr.io/yszgit/sp500-vol-simulator` | `docker/simulator/Dockerfile` |

1. **Pull request into `main`**: each image is built and smoke-tested (application
   imports or CLI execution) but not pushed, so a broken Dockerfile shows up before the merge.
2. **Merge into `main`** (which already passed CI under branch protection): the images are
   built, smoke-tested and pushed, tagged `latest` and `sha-<7-char commit>`.
3. **Verify**: a fresh runner starts the stack from the just-published images with
   `docker-compose.ghcr.yml`, trains and registers a champion on synthetic data, reloads the
   API, gets a forecast through the API and the frontend, and replays synthetic traffic
   through the published simulator.

To run a specific version, set `IMAGE_TAG`, e.g. `IMAGE_TAG=sha-0ef4324` before the
`docker compose -f docker-compose.yml -f docker-compose.ghcr.yml` commands. If the packages
are private, log in first with `docker login ghcr.io` (GitHub username + a personal access
token with `read:packages`).

## Tools

| Tool | Role in this project | Status |
|---|---|---|
| **MLflow** | tracking server (SQLite backend, proxied artifact store) + model registry | done |
| **Docker Compose** | starts the whole stack locally: MLflow, Postgres, API, frontend and Prefect by default; the simulator and the monitoring services (Evidently worker, Prometheus, Grafana) as opt-in profiles | done |
| **GitHub Actions** | CI: ruff + pytest on every push and PR, plus an integration job that tests the API container; CD: build, smoke-test and push images to GHCR on merge to main, then run the stack from them | done |
| **Prefect** | runs the training pipeline as a flow and retrains when drift is detected | done |
| **FastAPI** | model API: loads `@champion` from the registry, validated `/predict`, `/metrics`, hot reload | done |
| **Flask** | frontend form that calls the model API | done |
| **Traffic simulator** | replays held-out 2025 data through the API, with configurable drift injection | done |
| **Evidently** | periodic drift and delayed-label performance metrics | done |
| **PostgreSQL** | stores logged predictions and Evidently metrics | done |
| **Prometheus** | scrapes API and monitoring worker | done |
| **Grafana** | dashboards and alerts, provisioned as code; the drift alert triggers retraining | done |

## Team & task split

Four members, one stage of the pipeline each. Every member also reviews other members'
PRs with real comments.

| Member | Stage | Branches | Owns |
|---|---|---|---|
| Shaoze Ying ([@yszgit](https://github.com/yszgit)) | Training | `feature/mlflow-training`, `feature/cd-ghcr` | repo + CI setup, data ingestion, features, training pipeline, MLflow tracking and registry; CD workflow that publishes images to GHCR |
| Francois Charbonneau ([@f-x-sys](https://github.com/f-x-sys)) | Orchestration & traffic | `feature/training-flow`, `feature/traffic-simulator` | Prefect training flow and drift-triggered retraining; traffic simulator that replays unseen 2025 data with a drift switch |
| Renkai Zhu ([@Kevin04Bill](https://github.com/Kevin04Bill)) | Serving | `feature/model-api`, `feature/frontend` | FastAPI model API (loads `@champion`, `/predict` with input validation, `/metrics`, logs predictions to Postgres), Flask frontend, API integration test |
| Pengxin Wu ([@pengxin1020-lgtm](https://github.com/pengxin1020-lgtm)) | Monitoring | `feature/monitoring` | Postgres schema, Evidently drift/performance job, Prometheus, Grafana dashboards + alerts as code, drift-detection test, dashboard screenshots for this README |

Hand-offs: Renkai's API serves the model that Shaoze's training pipeline registers, Pengxin
monitors the predictions the API logs, and Pengxin's drift alert triggers Francois's retraining
flow, which registers a new champion and calls `POST /model/reload`.

## Git workflow

- `main` is protected: no direct pushes. Changes land through a pull request that needs
  **one approving review from a teammate who is not the author** and **green CI**
  (`lint`, `test` and `api-integration`).
- One branch per change, named by type: `feature/<task>`, `fix/<bug>`, `docs/<topic>`.
- Open a PR using the template: what changed, why, and how it was tested.
- Reviews should contain real comments, not just a click on Approve.
- Merge with a merge commit or rebase. **Squash merging is disabled.**
- Never commit secrets or data: use `.env` (git-ignored) locally and GitHub Actions
  secrets in CI.

```bash
git switch main && git pull
git switch -c feature/<your-task>
# ...work, commit often...
git push -u origin feature/<your-task>     # then open a PR on GitHub
```

## Monitoring dashboards

### Start monitoring

Monitoring is an opt-in Compose profile, so the existing API CI and normal serving stack
remain unchanged. From the repository root:

```bash
pip install -e ".[dev]"
docker compose --profile monitoring up -d --build
```

Use the same raw panel as training (`data/raw/sp500_panel.parquet`).
For a synthetic demo instead, set `MONITOR_SYNTHETIC=true` in your local `.env`,
then train and run the simulator using the same synthetic data. The default source is
`simulator`; if the simulator uses a different source label, set `MONITOR_SOURCE` accordingly.

- Grafana: http://localhost:3000 (local admin / admin unless changed in `.env`).
  Open **Volatility / S&P 500 Volatility — Monitoring**.
- Prometheus: http://localhost:9090; check **Status > Targets** for both scrape targets.
- Monitor logs: `docker compose logs -f monitoring`.
- Run one monitoring iteration: `docker compose --profile monitoring run --rm monitoring python -m volforecast.monitoring.job --once`.

### How the monitoring works

The worker reuses the API-owned `predictions` table, creates `monitoring_runs` and
`monitoring_feature_drift` with SQLAlchemy, and writes a snapshot every 60 seconds.
It reads the latest model version/run for the configured source and compares the last
1,000 rows (minimum 100) with a reproducible sample of up to 5,000 rows from the original
2020–2023 training split. Evidently applies the Population Stability Index (PSI) with a threshold
of 0.2 per feature. At least 4 of the 6 features must drift to trigger
the dataset drift flag. These are demo defaults, not calibrated production thresholds. 
The reference remains the original training period after retraining; updating it per champion requires agreement with the training owner.

For performance, the larger 10,000-row window is joined on `permno, as_of_date`.
The latest observed replay date is the watermark: only labels whose
`target_end_date` is on/before that date are evaluated. QLIKE, RMSE, MAE, and R²
reuse the training evaluation function. Missing/immature labels and undefined R² remain
unavailable rather than being reported as zero. This is a historical replay, not a live
market-data ingestion service.
Duplicate predictions for the same stock and date are removed,
keeping only the latest prediction for performance evaluation.

Prometheus scrapes `api:8000/metrics` and `monitoring:9101/metrics`.
Grafana provisions its source, dashboard, and drift alert from
`docker/grafana/provisioning/`. The alert fires if a successful monitoring job reports
drift for one minute. Insufficient data is not treated as normal data.

### Retraining hand-off

`RETRAIN_WEBHOOK_URL` (default `http://prefect:4200/drift-webhook`) points the alert's
contact point at the Prefect service. When the alert fires, Grafana POSTs its webhook, the
receiver starts the training flow in the background (a second alert while it runs gets
`training_already_running`), and the flow registers the new champion and calls
`POST /model/reload`. `TRAIN_SYNTHETIC` (default `true`) decides whether retraining uses
synthetic data or the real panel in `data/raw`.

### Demo and screenshots

1. Train/register the champion and reload the API as described above.
2. Run the teammate's simulator in normal mode; wait for at least 100 predictions and
   two monitoring iterations. Capture the dashboard and note the real outcome (natural
   2025 drift is possible).
3. Enable the simulator's drift switch; wait until the shifted data replaces the drift
   window and the alert has fired. Capture the dashboard and alert.
4. Continue replay across at least five trading days for performance labels to mature.

End-to-end run on synthetic data (`MONITOR_SYNTHETIC=true`), champion v2 (`har_ols`):

**Normal traffic.** The simulator replayed all 9,216 held-out 2025 rows. Only 1 of 6
features crossed PSI 0.2, so the dataset flag stayed NORMAL; QLIKE, RMSE and MAE are
computed on the matured labels.

![Monitoring dashboard under normal traffic](docs/monitoring-normal.webp)

**Drifted traffic.** 1,116 rows built from the simulator's drift-mode values (volatility
features and `ret_m` scaled by 2) were sent to `/predict` with `source="simulator"`. Five of
six features drifted (83%), the flag switched to DRIFT and QLIKE/RMSE rose.

![Monitoring dashboard after drift is injected](docs/monitoring-drift.webp)

Then, with no manual step: the alert went from Pending to Firing after one minute, Grafana
called the Prefect webhook 30 s later, the flow retrained all candidates, registered
`har_ols` as champion v3, and the API reloaded it (`/model` reported v3, and
`volapi_model_reloads_total` went up by one).

Tests: `pytest tests/test_monitoring.py tests/test_cd.py -v`.
