"""Synthetic-data unit tests for Phase 5 model pipeline and champion artifact."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from mp211.train import build_model_pipeline
from mp211.utils import load_params, resolve_path


def _make_synthetic_xy(n: int = 80, seed: int = 123) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {
            "trip_hours": np.round(rng.uniform(2.0, 20.0, size=n), 1),
            "distance_from_shore_km": np.round(rng.uniform(3.0, 55.0, size=n), 1),
            "crew": rng.integers(2, 13, size=n),
            "wave_height_m": np.round(rng.uniform(0.3, 4.0, size=n), 2),
            "water_temp_c": np.round(rng.uniform(22.0, 32.0, size=n), 1),
            "net_length_m": rng.integers(150, 1450, size=n),
            "boat": rng.choice(["country_boat", "motorised", "trawler"], size=n),
            "harbour": rng.choice(["North Jetty", "South Jetty", "Lagoon"], size=n),
        }
    )
    y = pd.Series(
        240.0
        + 9.5 * X["trip_hours"]
        + 1.5 * X["distance_from_shore_km"]
        - 60.0 * X["wave_height_m"]
        + 0.05 * X["net_length_m"]
        + rng.normal(0, 5.0, size=n),
        name="catch_kg",
    )
    return X, y


def test_params_yaml_loaded_cleanly_and_excludes_leakage() -> None:
    params = load_params()
    features = params["features"]["numeric"] + params["features"]["categorical"]

    assert len(features) == 8
    assert "kg_sold_at_auction" not in features
    assert params["project"]["target_column"] == "catch_kg"
    assert params["validation"]["max_wave_height_m"] == 5.0
    assert params["validation"]["min_trip_hours"] == 1.5


def test_pipeline_fit_predict_and_joblib_roundtrip(tmp_path: Path) -> None:
    params = load_params()
    num_cols = list(params["features"]["numeric"])
    cat_cols = list(params["features"]["categorical"])
    X, y = _make_synthetic_xy()

    pipeline = build_model_pipeline(
        model_name="ridge",
        model_params=params["training"]["models"]["ridge"],
        numeric_cols=num_cols,
        categorical_cols=cat_cols,
        random_state=42,
    )
    pipeline.fit(X, y)

    artifact_path = tmp_path / "synthetic_model.joblib"
    joblib.dump(pipeline, artifact_path)
    reloaded = joblib.load(artifact_path)

    sample = X.head(5).copy()
    preds_orig = pipeline.predict(sample)
    preds_loaded = reloaded.predict(sample)

    assert preds_loaded.shape == (5,)
    assert np.all(np.isfinite(preds_loaded))
    np.testing.assert_allclose(preds_orig, preds_loaded, atol=1e-12)

    # Unknown categorical values must be ignored cleanly without raising
    unseen = sample.iloc[[0]].copy()
    unseen["boat"] = "unseen_boat_type"
    unseen_pred = reloaded.predict(unseen)
    assert unseen_pred.shape == (1,)
    assert np.isfinite(unseen_pred[0])


def test_committed_champion_model_loads_and_predicts() -> None:
    params = load_params()
    model_path = resolve_path(params["paths"]["model_output"])
    assert model_path.exists(), f"Champion model missing at {model_path}"

    model = joblib.load(model_path)
    sample = pd.DataFrame(
        [
            {
                "trip_hours": 10.5,
                "distance_from_shore_km": 25.0,
                "crew": 7,
                "wave_height_m": 1.5,
                "water_temp_c": 27.0,
                "net_length_m": 800,
                "boat": "motorised",
                "harbour": "North Jetty",
            },
            {
                "trip_hours": 16.0,
                "distance_from_shore_km": 40.0,
                "crew": 10,
                "wave_height_m": 2.4,
                "water_temp_c": 26.5,
                "net_length_m": 1200,
                "boat": "trawler",
                "harbour": "Lagoon",
            },
        ]
    )
    preds = model.predict(sample)
    assert preds.shape == (2,)
    assert np.all(np.isfinite(preds))
    assert np.all(preds > 0.0)
