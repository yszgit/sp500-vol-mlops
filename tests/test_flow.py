import subprocess
import sys
from unittest.mock import Mock

import pytest

from volforecast import flow


# Verify the training command
def test_train_model(monkeypatch):
    mock_run = Mock()
    monkeypatch.setattr(flow.subprocess, "run", mock_run)
    monkeypatch.delenv("TRAIN_SYNTHETIC", raising=False)

    flow.train_model.fn()

    mock_run.assert_called_once_with(
        [sys.executable, "-m", "volforecast.train", "--synthetic"],
        check=True,
    )


# TRAIN_SYNTHETIC=false retrains on the real panel instead of synthetic data
@pytest.mark.parametrize("value", ["false", "False", "0", "no"])
def test_train_model_on_real_data(monkeypatch, value):
    mock_run = Mock()
    monkeypatch.setattr(flow.subprocess, "run", mock_run)
    monkeypatch.setenv("TRAIN_SYNTHETIC", value)

    flow.train_model.fn()

    mock_run.assert_called_once_with([sys.executable, "-m", "volforecast.train"], check=True)


# Verify the API reload request
def test_reload_model(monkeypatch):
    mock_response = Mock()
    mock_response.json.return_value = {"version": "6"}

    mock_post = Mock(return_value=mock_response)

    monkeypatch.setattr(flow.requests, "post", mock_post)
    monkeypatch.setattr(flow, "API_URL", "http://localhost:8000")
    monkeypatch.setattr(flow, "ADMIN_TOKEN", "")

    result = flow.reload_model.fn()

    mock_post.assert_called_once_with(
        "http://localhost:8000/model/reload",
        headers={},
        timeout=60,
    )

    mock_response.raise_for_status.assert_called_once()
    assert result == {"version": "6"}


# Verify training happens before deployment
def test_training_flow(monkeypatch):
    calls = []

    monkeypatch.setattr(flow, "train_model", lambda: calls.append("train"))
    monkeypatch.setattr(flow, "reload_model", lambda: calls.append("reload"))

    flow.training_flow.fn()

    assert calls == ["train", "reload"]


# Prevent deployment if training fails
def test_training_failure(monkeypatch):
    mock_train = Mock(side_effect=subprocess.CalledProcessError(1, "train"))
    mock_reload = Mock()

    monkeypatch.setattr(flow, "train_model", mock_train)
    monkeypatch.setattr(flow, "reload_model", mock_reload)

    with pytest.raises(subprocess.CalledProcessError):
        flow.training_flow.fn()

    mock_reload.assert_not_called()
