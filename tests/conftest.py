import mlflow
import pytest

from volforecast.features import build_features, make_splits
from volforecast.synthetic import make_synthetic_panel
from volforecast.train import run_training


@pytest.fixture(scope="session")
def panel():
    return make_synthetic_panel(n_stocks=40, seed=42)


@pytest.fixture(scope="session")
def splits(panel):
    return make_splits(build_features(panel))


@pytest.fixture(scope="session")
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
