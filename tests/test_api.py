import json
import sys
from pathlib import Path
from unittest.mock import patch

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app, handler


LOT = {
    "storage_days": 350, "temp_set_c": 4.5, "humidity_pct": 82,
    "power_cuts_hours": 1.5, "bag_weight_kg": 20, "door_openings_per_day": 6,
    "crop": "potato", "chamber": "Chamber 1",
}


@pytest.fixture
def client():
    with TestClient(app) as client:
        yield client


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_boundary_prediction_matches_champion(client, capsys):
    path = Path(__file__).resolve().parents[1] / "models" / "model.joblib"
    expected = joblib.load(path).predict(pd.DataFrame([LOT]))[0]
    with patch.object(handler, "stream", sys.stdout):
        response = client.post("/predict", json=LOT)
    assert response.status_code == 200
    assert response.json()["prediction"] == pytest.approx(expected)
    assert json.loads(capsys.readouterr().out) == {
        "event": "prediction", "prediction": response.json()["prediction"],
    }


@pytest.mark.parametrize("changes", [
    {"storage_days": 351}, {"bag_weight_kg": 19.99}, {"record_id": "unexpected"},
])
def test_invalid_request_skips_model(client, changes):
    with patch.object(app.state.model, "predict") as predict:
        assert client.post("/predict", json=LOT | changes).status_code == 422
        predict.assert_not_called()


def test_missing_field(client):
    assert client.post("/predict", json={k: v for k, v in LOT.items() if k != "crop"}).status_code == 422
