"""Replay unseen test data through the model API, with optional drift injection."""
# Data preparation and drift injection

from __future__ import annotations

import argparse
import logging
import time

import httpx
import pandas as pd

from volforecast import config
from volforecast.train import load_panel, prepare_data

log = logging.getLogger(__name__)


# Load unseen test observations in chronological order
def load_test_data(
    synthetic: bool = False,
    data_path: str | None = None,
) -> pd.DataFrame:
    panel = load_panel(data_path=data_path, synthetic=synthetic)
    test_data = prepare_data(panel)["test"]

    return test_data.sort_values(["date", "permno"]).reset_index(drop=True)


# Simulate a shift toward higher market volatility
def inject_drift(
    data: pd.DataFrame,
    factor: float = 2.0,
) -> pd.DataFrame:
    drifted = data.copy()

    columns = [*config.VOL_FEATURES, "ret_m"]
    drifted[columns] = drifted[columns] * factor

    return drifted


# Convert observations into the API request format
def build_payload(data: pd.DataFrame) -> dict:
    rows = data[["permno", "date", *config.ALL_FEATURES]].copy()

    rows["date"] = rows["date"].dt.strftime("%Y-%m-%d")
    rows = rows.rename(columns={"date": "as_of_date"})

    return {
        "instances": rows.to_dict("records"),
        "source": "simulator",
    }


# Send a batch of observations to the model API
def send_predictions(
    payload: dict,
    api_url: str = config.API_URL,
) -> dict:
    response = httpx.post(
        f"{api_url}/predict",
        json=payload,
        timeout=60,
    )

    response.raise_for_status()

    return response.json()


# Replay observations chronologically, one trading day at a time
def run_simulator(
    data: pd.DataFrame,
    api_url: str = config.API_URL,
    interval: float = 1.0,
) -> int:
    total = 0

    for date, batch in data.groupby("date", sort=True):
        for start in range(0, len(batch), config.MAX_BATCH):
            chunk = batch.iloc[start : start + config.MAX_BATCH]

            payload = build_payload(chunk)
            result = send_predictions(payload, api_url)

            count = len(result["predictions"])
            total += count

            log.info(
                "Date: %s | Predictions: %d | Model: v%s | Total: %d",
                date.strftime("%Y-%m-%d"),
                count,
                result["model"]["version"],
                total,
            )

        time.sleep(interval)

    return total


# Command-line interface
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--data-path", default=None)
    parser.add_argument("--api-url", default=config.API_URL)
    parser.add_argument("--drift", action="store_true")
    parser.add_argument("--drift-factor", type=float, default=2.0)
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--start-date", default=None)
    parser.add_argument("--end-date", default=None)

    args = parser.parse_args()

    if not 0 <= args.interval < float("inf"):
        parser.error("--interval must be finite and non-negative")

    if not 1.0 <= args.drift_factor < float("inf"):
        parser.error("--drift-factor must be finite and at least 1")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    data = load_test_data(
        synthetic=args.synthetic,
        data_path=args.data_path,
    )

    if args.start_date:
        data = data.loc[data["date"] >= pd.Timestamp(args.start_date)]

    if args.end_date:
        data = data.loc[data["date"] <= pd.Timestamp(args.end_date)]

    if data.empty:
        parser.error("No test observations in the selected date range")

    if args.drift:
        data = inject_drift(data, factor=args.drift_factor)

    log.info("Mode: %s", "drifted" if args.drift else "normal")
    log.info("Observations: %d", len(data))

    total = run_simulator(data, args.api_url, args.interval)

    log.info("Simulation complete. Total predictions: %d", total)


if __name__ == "__main__":
    main()
