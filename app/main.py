"""FastAPI prediction service for MP211 --- Fishing Boat Catch (Kochi)."""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mp211.utils import load_params, resolve_path  # noqa: E402

FEATURE_ORDER = [
    "trip_hours",
    "distance_from_shore_km",
    "crew",
    "wave_height_m",
    "water_temp_c",
    "net_length_m",
    "boat",
    "harbour",
]


class JsonLogFormatter(logging.Formatter):
    """Format log records as single-line JSON strings for stdout logging."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        extra_fields = getattr(record, "structured", None)
        if isinstance(extra_fields, dict):
            payload.update(extra_fields)
        return json.dumps(payload, default=str)


class StdoutStreamHandler(logging.StreamHandler):
    """StreamHandler that always writes to the active sys.stdout stream."""

    def __init__(self) -> None:
        super().__init__(sys.stdout)

    def emit(self, record: logging.LogRecord) -> None:
        self.stream = sys.stdout
        super().emit(record)


def configure_json_logger(name: str = "mp211.api") -> logging.Logger:
    """Configure a stdout-only JSON logger (never writes to log files)."""
    log = logging.getLogger(name)
    log.setLevel(logging.INFO)
    log.propagate = False

    # Keep exactly one stdout StreamHandler; remove any stale handlers
    log.handlers.clear()
    handler = StdoutStreamHandler()
    handler.setFormatter(JsonLogFormatter())
    log.addHandler(handler)
    return log


logger = configure_json_logger()


class PredictionRequest(BaseModel):
    """Exact 8-field request schema with client validation rules."""

    model_config = ConfigDict(extra="forbid")

    trip_hours: float = Field(
        ...,
        ge=1.5,
        description="Length of fishing trip in hours (client rule: >= 1.5).",
    )
    distance_from_shore_km: float = Field(
        ...,
        description="Furthest distance from shore in km.",
    )
    crew: int = Field(
        ...,
        description="Number of crew members on board.",
    )
    wave_height_m: float = Field(
        ...,
        le=5,
        description="Average wave height in metres (client rule: <= 5).",
    )
    water_temp_c: float = Field(
        ...,
        description="Sea surface temperature in degrees Celsius.",
    )
    net_length_m: float = Field(
        ...,
        description="Net length in metres.",
    )
    boat: str = Field(
        ...,
        min_length=1,
        description="Boat type (country_boat, motorised, trawler).",
    )
    harbour: str = Field(
        ...,
        min_length=1,
        description="Home harbour (North Jetty, South Jetty, Lagoon).",
    )


class PredictionResponse(BaseModel):
    """Prediction response returning the estimated catch in kg."""

    catch_kg: float
    prediction: float


def get_model_path() -> Path:
    """Resolve the champion model path from env override or params.yaml."""
    override = os.environ.get("MP211_MODEL_PATH")
    if override:
        return Path(override)
    params = load_params(root=PROJECT_ROOT)
    return resolve_path(params["paths"]["model_output"], root=PROJECT_ROOT)


def load_champion_model(model_path: Path | None = None) -> Any:
    """Load the serialized champion scikit-learn pipeline safely."""
    target_path = model_path if model_path is not None else get_model_path()
    if not target_path.exists():
        raise FileNotFoundError(f"Champion model artifact not found at {target_path}")
    return joblib.load(target_path)


def _ensure_model_loaded(fastapi_app: FastAPI) -> Any:
    """Return the loaded model from app.state, attempting lazy load if unset."""
    model = getattr(fastapi_app.state, "model", None)
    if model is not None:
        return model

    try:
        model = load_champion_model()
        fastapi_app.state.model = model
        return model
    except Exception as exc:
        logger.error(
            "model_load_failed",
            extra={
                "structured": {
                    "event": "model_load_error",
                    "error_type": type(exc).__name__,
                }
            },
        )
        raise HTTPException(status_code=503, detail="Champion model is unavailable.") from exc


@asynccontextmanager
async def lifespan(fastapi_app: FastAPI):
    """Load the champion model on service startup."""
    if getattr(fastapi_app.state, "model", None) is None:
        try:
            fastapi_app.state.model = load_champion_model()
            logger.info(
                "model_loaded",
                extra={
                    "structured": {
                        "event": "startup",
                        "model_path": str(get_model_path().name),
                    }
                },
            )
        except Exception as exc:
            fastapi_app.state.model = None
            logger.error(
                "startup_model_load_failed",
                extra={
                    "structured": {
                        "event": "startup_error",
                        "error_type": type(exc).__name__,
                    }
                },
            )
    yield


app = FastAPI(
    title="MP211 Fishing Boat Catch Prediction Service",
    description="Predicts fishing boat catch_kg for Kochi Fisherfolk Cooperative (Group G147).",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", responses={503: {"description": "Champion model is unavailable"}})
def health() -> dict[str, str]:
    """Liveness and readiness health check endpoint."""
    if getattr(app.state, "model", None) is None:
        raise HTTPException(status_code=503, detail="Champion model is unavailable.")
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> PredictionResponse:
    """Predict catch_kg for a single fishing trip and emit one JSON log line to stdout."""
    start = time.perf_counter()
    model = _ensure_model_loaded(app)

    row = request.model_dump()
    features_df = pd.DataFrame([row], columns=FEATURE_ORDER)

    try:
        raw_pred = model.predict(features_df)
        pred_value = round(float(raw_pred[0]), 4)
    except Exception as exc:
        logger.error(
            "prediction_failed",
            extra={
                "structured": {
                    "event": "prediction_error",
                    "endpoint": "/predict",
                    "error_type": type(exc).__name__,
                }
            },
        )
        raise HTTPException(status_code=500, detail="Model prediction failed.") from exc

    latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
    logger.info(
        "prediction_completed",
        extra={
            "structured": {
                "event": "prediction",
                "endpoint": "/predict",
                "status_code": 200,
                "boat": request.boat,
                "harbour": request.harbour,
                "predicted_catch_kg": pred_value,
                "latency_ms": latency_ms,
            }
        },
    )
    return PredictionResponse(catch_kg=pred_value, prediction=pred_value)


@app.get("/", include_in_schema=False)
def dashboard() -> RedirectResponse:
    return RedirectResponse(url="forecast/")


app.mount("/forecast", StaticFiles(directory=PROJECT_ROOT / "docs", html=True), name="forecast")
