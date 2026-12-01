"""FastAPI TestClient tests for /health, /predict, Pydantic rules, and JSON logging."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import StdoutStreamHandler, app, configure_json_logger


VALID_PAYLOAD: dict[str, Any] = {
    "trip_hours": 10.5,
    "distance_from_shore_km": 25.0,
    "crew": 7,
    "wave_height_m": 1.5,
    "water_temp_c": 27.0,
    "net_length_m": 800,
    "boat": "motorised",
    "harbour": "North Jetty",
}


class _SpyModel:
    """Stub model that fails immediately if called during invalid-request tests."""

    def __init__(self, should_fail: bool = False) -> None:
        self.called = False
        self.should_fail = should_fail

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        self.called = True
        if self.should_fail:
            raise RuntimeError("Simulated inference error")
        return np.array([350.25], dtype=float)


@pytest.fixture()
def restore_app_model():
    """Preserve and restore app.state.model around tests that inject stubs."""
    original = getattr(app.state, "model", None)
    yield
    app.state.model = original


def test_health_endpoint_returns_ok() -> None:
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_dashboard_and_browser_model_are_served() -> None:
    with TestClient(app) as client:
        dashboard = client.get("/")
        model = client.get("/forecast/model.json")

    assert dashboard.status_code == 200
    assert dashboard.url.path == "/forecast/"
    assert "Catch forecast" in dashboard.text
    assert model.status_code == 200
    assert len(model.json()["numeric"]) == 6


def test_health_endpoint_returns_503_when_champion_is_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, restore_app_model: None
) -> None:
    monkeypatch.setenv("MP211_MODEL_PATH", str(tmp_path / "missing.joblib"))
    app.state.model = None

    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 503
    assert response.json() == {"detail": "Champion model is unavailable."}


def test_predict_endpoint_succeeds_with_champion_model() -> None:
    app.state.model = None
    with TestClient(app) as client:
        response = client.post("/predict", json=VALID_PAYLOAD)

    assert response.status_code == 200
    body = response.json()
    assert "catch_kg" in body and "prediction" in body
    assert isinstance(body["catch_kg"], float)
    assert body["catch_kg"] == body["prediction"]
    assert np.isfinite(body["catch_kg"])
    assert body["catch_kg"] > 0.0


@pytest.mark.parametrize("bad_wave", [4.01, 5.0, 12.0])
def test_predict_rejects_wave_height_above_4_before_model(
    bad_wave: float, restore_app_model: None
) -> None:
    spy = _SpyModel()
    app.state.model = spy
    payload = {**VALID_PAYLOAD, "wave_height_m": bad_wave}

    with TestClient(app) as client:
        response = client.post("/predict", json=payload)

    assert response.status_code == 422
    assert spy.called is False


@pytest.mark.parametrize("bad_hours", [1.49, 1.0, 0.0, -2.0])
def test_predict_rejects_trip_hours_below_1_5_before_model(
    bad_hours: float, restore_app_model: None
) -> None:
    spy = _SpyModel()
    app.state.model = spy
    payload = {**VALID_PAYLOAD, "trip_hours": bad_hours}

    with TestClient(app) as client:
        response = client.post("/predict", json=payload)

    assert response.status_code == 422
    assert spy.called is False


def test_predict_accepts_exact_boundary_values(restore_app_model: None) -> None:
    spy = _SpyModel()
    app.state.model = spy
    boundary_payload = {**VALID_PAYLOAD, "wave_height_m": 4.0, "trip_hours": 1.5}

    with TestClient(app) as client:
        response = client.post("/predict", json=boundary_payload)

    assert response.status_code == 200
    assert spy.called is True
    assert response.json()["catch_kg"] == 350.25


def test_predict_rejects_missing_or_extra_fields(restore_app_model: None) -> None:
    spy = _SpyModel()
    app.state.model = spy

    missing_field = {k: v for k, v in VALID_PAYLOAD.items() if k != "boat"}
    extra_leaking_field = {**VALID_PAYLOAD, "kg_sold_at_auction": 375.0}

    with TestClient(app) as client:
        r_missing = client.post("/predict", json=missing_field)
        r_extra = client.post("/predict", json=extra_leaking_field)

    assert r_missing.status_code == 422
    assert r_extra.status_code == 422
    assert spy.called is False


def test_predict_emits_structured_json_log_line_to_stdout(
    capsys: pytest.CaptureFixture[str], restore_app_model: None
) -> None:
    # Verify our logger factory attaches only a stdout StreamHandler (never a FileHandler)
    fresh_logger = configure_json_logger("mp211.api.handler_check")
    assert len(fresh_logger.handlers) == 1
    assert isinstance(fresh_logger.handlers[0], StdoutStreamHandler)
    assert not isinstance(fresh_logger.handlers[0], logging.FileHandler)
    assert fresh_logger.propagate is False

    app.state.model = _SpyModel()
    with TestClient(app) as client:
        capsys.readouterr()  # Clear any startup logs before calling /predict
        response = client.post("/predict", json=VALID_PAYLOAD)

    assert response.status_code == 200
    captured = capsys.readouterr()
    lines = [line for line in captured.out.splitlines() if line.strip()]
    assert len(lines) == 1, f"Expected exactly 1 JSON log line on stdout, got: {lines}"

    log_obj = json.loads(lines[0])
    assert log_obj["event"] == "prediction"
    assert log_obj["endpoint"] == "/predict"
    assert log_obj["status_code"] == 200
    assert log_obj["boat"] == "motorised"
    assert log_obj["harbour"] == "North Jetty"
    assert log_obj["predicted_catch_kg"] == 350.25
    assert isinstance(log_obj["latency_ms"], (int, float))
    assert "timestamp" in log_obj
    # Confirm no personal details are logged
    for forbidden in ("customer_name", "email", "phone", "address"):
        assert forbidden not in log_obj


def test_predict_handles_internal_model_error_safely(restore_app_model: None) -> None:
    app.state.model = _SpyModel(should_fail=True)
    with TestClient(app) as client:
        response = client.post("/predict", json=VALID_PAYLOAD)

    assert response.status_code == 500
    assert response.json()["detail"] == "Model prediction failed."
