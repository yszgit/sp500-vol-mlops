import os
import subprocess
import sys

import requests
from dotenv import load_dotenv
from prefect import flow, task

load_dotenv()

API_URL = os.getenv("API_URL", "http://localhost:8000")
ADMIN_TOKEN = os.getenv("ADMIN_TOKEN", "")


def use_synthetic() -> bool:
    """TRAIN_SYNTHETIC=false retrains on the real panel at DATA_PATH; anything else is synthetic."""
    return os.getenv("TRAIN_SYNTHETIC", "true").strip().lower() not in {"false", "0", "no"}


# Execute the existing training pipeline
@task(log_prints=True)
def train_model():
    args = ["--synthetic"] if use_synthetic() else []
    subprocess.run([sys.executable, "-m", "volforecast.train", *args], check=True)


# Reload the newly registered champion
@task
def reload_model():
    headers = {"X-Admin-Token": ADMIN_TOKEN} if ADMIN_TOKEN else {}

    response = requests.post(f"{API_URL}/model/reload", headers=headers, timeout=60)

    response.raise_for_status()
    return response.json()


# Orchestrate training and deployment
@flow(name="stock-volatility-training", log_prints=True)
def training_flow():
    train_model()
    return reload_model()


if __name__ == "__main__":
    training_flow()
