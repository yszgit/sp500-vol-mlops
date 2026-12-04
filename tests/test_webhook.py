from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from volforecast import webhook

client = TestClient(webhook.app)


# Verify webhook health
def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


# Verify webhook triggers training
def test_drift_webhook(monkeypatch):
    mock_training = Mock()
    monkeypatch.setattr(webhook, "training_flow", mock_training)

    response = client.post("/drift-webhook")

    assert response.status_code == 200
    assert response.json() == {"status": "training_triggered"}
    mock_training.assert_called_once()
    assert not webhook.training_lock.locked()


# Prevent simultaneous training
def test_training_already_running(monkeypatch):
    mock_training = Mock()
    monkeypatch.setattr(webhook, "training_flow", mock_training)

    webhook.training_lock.acquire()

    try:
        response = client.post("/drift-webhook")

        assert response.status_code == 200
        assert response.json() == {
            "status": "training_already_running"
        }
        mock_training.assert_not_called()

    finally:
        webhook.training_lock.release()


# Release the lock even if training fails
def test_training_failure_releases_lock(monkeypatch):
    mock_training = Mock(
        side_effect=RuntimeError("Training failed")
    )
    monkeypatch.setattr(webhook, "training_flow", mock_training)

    webhook.training_lock.acquire()

    with pytest.raises(RuntimeError):
        webhook.run_training()

    assert not webhook.training_lock.locked()
