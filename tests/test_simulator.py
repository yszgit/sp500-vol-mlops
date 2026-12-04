from unittest.mock import Mock, patch

import httpx
import pandas as pd
import pytest

from volforecast import config, simulator


# Small sample dataset shared by the tests
@pytest.fixture
def sample_data():
    return pd.DataFrame(
        {
            "permno": [10001, 10002, 10001],
            "date": pd.to_datetime(["2025-01-01", "2025-01-01", "2025-01-02"]),
            "rv_d": [0.18, 0.20, 0.22],
            "rv_w": [0.22, 0.24, 0.26],
            "rv_m": [0.25, 0.27, 0.29],
            "mkt_rv_w": [0.16, 0.16, 0.18],
            "ret_m": [0.03, -0.02, 0.01],
            "log_volume_ratio": [0.1, 0.2, 0.3],
        }
    )


# Test 1: Load and sort unseen test data
def test_load_test_data():
    data = simulator.load_test_data(synthetic=True)

    assert not data.empty
    assert data["date"].dt.year.eq(2025).all()
    assert data["date"].is_monotonic_increasing

    expected = data.sort_values(["date", "permno"])
    pd.testing.assert_frame_equal(data, expected)


# Test 2: Multiply selected features
def test_inject_drift(sample_data):
    drifted = simulator.inject_drift(sample_data, factor=2.0)

    columns = [*config.VOL_FEATURES, "ret_m"]

    pd.testing.assert_frame_equal(
        drifted[columns],
        sample_data[columns] * 2.0,
    )

    pd.testing.assert_series_equal(
        drifted["log_volume_ratio"],
        sample_data["log_volume_ratio"],
    )


# Test 3: Preserve original observations
def test_inject_drift_preserves_original(sample_data):
    original = sample_data.copy()

    simulator.inject_drift(sample_data)

    pd.testing.assert_frame_equal(sample_data, original)


# Test 4: Match the API request structure
def test_build_payload(sample_data):
    payload = simulator.build_payload(sample_data)

    assert payload["source"] == "simulator"
    assert len(payload["instances"]) == 3

    row = payload["instances"][0]

    assert row["permno"] == 10001
    assert row["as_of_date"] == "2025-01-01"
    assert set(row) == {
        "permno",
        "as_of_date",
        *config.ALL_FEATURES,
    }


# Test 5: Send the correct HTTP request
def test_send_predictions(sample_data):
    payload = simulator.build_payload(sample_data)

    response = Mock()
    response.json.return_value = {"predictions": []}

    with patch("volforecast.simulator.httpx.post", return_value=response) as post:
        result = simulator.send_predictions(payload, api_url="http://localhost:8000")

    post.assert_called_once_with(
        "http://localhost:8000/predict",
        json=payload,
        timeout=60,
    )

    response.raise_for_status.assert_called_once()
    assert result == {"predictions": []}


# Test 6: Raise an exception when the API fails
def test_send_predictions_failure(sample_data):
    response = Mock()
    response.raise_for_status.side_effect = httpx.HTTPStatusError(
        "Request failed",
        request=Mock(),
        response=Mock(),
    )

    with (
        patch("volforecast.simulator.httpx.post", return_value=response),
        pytest.raises(httpx.HTTPStatusError),
    ):
        simulator.send_predictions(simulator.build_payload(sample_data))


# Test 7: Replay observations by date
def test_run_simulator(sample_data):
    responses = [
        {"predictions": [{}, {}], "model": {"version": "6"}},
        {"predictions": [{}], "model": {"version": "6"}},
    ]

    with (
        patch(
            "volforecast.simulator.send_predictions",
            side_effect=responses,
        ) as send,
        patch("volforecast.simulator.time.sleep"),
    ):
        total = simulator.run_simulator(sample_data, interval=0)

    assert total == 3
    assert send.call_count == 2

    first = send.call_args_list[0].args[0]
    second = send.call_args_list[1].args[0]

    assert len(first["instances"]) == 2
    assert first["instances"][0]["as_of_date"] == "2025-01-01"
    assert second["instances"][0]["as_of_date"] == "2025-01-02"


# Test 8: Respect the maximum API batch size
def test_run_simulator_batch_limit(sample_data):
    data = pd.concat(
        [sample_data.iloc[[0]]] * (config.MAX_BATCH + 1),
        ignore_index=True,
    )

    def mock_send(payload, api_url):
        return {
            "predictions": [{}] * len(payload["instances"]),
            "model": {"version": "6"},
        }

    with (
        patch(
            "volforecast.simulator.send_predictions",
            side_effect=mock_send,
        ) as send,
        patch("volforecast.simulator.time.sleep"),
    ):
        total = simulator.run_simulator(data, interval=0)

    assert total == config.MAX_BATCH + 1
    assert send.call_count == 2

    first = send.call_args_list[0].args[0]
    second = send.call_args_list[1].args[0]

    assert len(first["instances"]) == config.MAX_BATCH
    assert len(second["instances"]) == 1
