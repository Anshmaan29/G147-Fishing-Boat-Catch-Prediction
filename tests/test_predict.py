"""Automated tests for Phase 11 holdout inference and prediction validation."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from mlflow.tracking import MlflowClient

from mp211.predict import (
    EXPECTED_OUTPUT_COLUMNS,
    generate_predictions_df,
    validate_predictions_df,
)
from mp211.train import build_model_pipeline
from mp211.utils import load_params, resolve_path


def _make_synthetic_holdout(n: int = 30, seed: int = 77) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "record_id": [f"H{i:05d}" for i in range(1, n + 1)],
            "date": pd.date_range("2026-09-01", periods=n, freq="D").strftime("%Y-%m-%d"),
            "trip_hours": np.round(rng.uniform(3.0, 20.0, size=n), 1),
            "distance_from_shore_km": np.round(rng.uniform(2.0, 60.0, size=n), 1),
            "crew": rng.integers(2, 13, size=n),
            "wave_height_m": np.round(rng.uniform(1.4, 4.2, size=n), 2),
            "water_temp_c": np.round(rng.uniform(22.0, 32.0, size=n), 1),
            "net_length_m": rng.integers(100, 1500, size=n),
            "boat": rng.choice(["country_boat", "motorised", "trawler"], size=n),
            "harbour": rng.choice(["North Jetty", "South Jetty", "Lagoon"], size=n),
        }
    )


def test_generate_and_validate_predictions_on_synthetic_holdout(tmp_path: Path) -> None:
    params = load_params()
    num_cols = list(params["features"]["numeric"])
    cat_cols = list(params["features"]["categorical"])
    feat_cols = num_cols + cat_cols

    train_syn = _make_synthetic_holdout(n=60, seed=1)
    y_syn = pd.Series(250.0 + 8.0 * train_syn["trip_hours"] - 40.0 * train_syn["wave_height_m"])

    pipe = build_model_pipeline(
        model_name="ridge",
        model_params=params["training"]["models"]["ridge"],
        numeric_cols=num_cols,
        categorical_cols=cat_cols,
        random_state=42,
    )
    pipe.fit(train_syn[feat_cols], y_syn)

    holdout_syn = _make_synthetic_holdout(n=25, seed=2)
    preds_df = generate_predictions_df(pipe, holdout_syn, feature_cols=feat_cols)

    out_csv = tmp_path / "synthetic_predictions.csv"
    preds_df.to_csv(out_csv, index=False)
    reloaded = pd.read_csv(out_csv)

    result = validate_predictions_df(reloaded, holdout_syn)
    assert result["passed"] is True
    assert result["columns"] == EXPECTED_OUTPUT_COLUMNS
    assert result["row_count"] == 25
    assert result["unique_record_ids"] == 25
    assert result["null_count"] == 0


def test_validate_predictions_rejects_schema_id_and_nan_defects() -> None:
    holdout_syn = _make_synthetic_holdout(n=5, seed=3)
    good = pd.DataFrame(
        {
            "record_id": holdout_syn["record_id"].tolist(),
            "prediction": [300.0, 310.0, 290.0, 280.0, 320.0],
        }
    )
    assert validate_predictions_df(good, holdout_syn)["passed"] is True

    # Wrong column order
    with pytest.raises(ValueError, match="Invalid prediction columns"):
        validate_predictions_df(good[["prediction", "record_id"]], holdout_syn)

    # Extra column
    extra = good.assign(extra_col=1)
    with pytest.raises(ValueError, match="Invalid prediction columns"):
        validate_predictions_df(extra, holdout_syn)

    # Duplicate ID
    dup = good.copy()
    dup.loc[4, "record_id"] = dup.loc[0, "record_id"]
    with pytest.raises(ValueError, match="Duplicate record_id"):
        validate_predictions_df(dup, holdout_syn)

    # Missing / NaN prediction
    with_nan = good.copy()
    with_nan.loc[2, "prediction"] = np.nan
    with pytest.raises(ValueError, match="Null/NaN"):
        validate_predictions_df(with_nan, holdout_syn)

    # Non-finite prediction
    with_inf = good.copy()
    with_inf.loc[1, "prediction"] = np.inf
    with pytest.raises(ValueError, match="Non-finite"):
        validate_predictions_df(with_inf, holdout_syn)


def test_champion_registry_and_final_holdout_predictions_artifact() -> None:
    params = load_params()
    mlflow_cfg = params["mlflow"]
    paths = params["paths"]
    feat_cols = list(params["features"]["numeric"]) + list(params["features"]["categorical"])

    # 1. Verify MLflow Registry @champion points to Version 2 in mlflow.db
    client = MlflowClient(tracking_uri=str(mlflow_cfg["tracking_uri"]))
    champ_mv = client.get_model_version_by_alias(
        str(mlflow_cfg["registered_model_name"]),
        str(mlflow_cfg["champion_alias"]),
    )
    assert int(champ_mv.version) == 2

    # 2. Verify committed holdout_predictions.csv matches holdout schema & champion joblib model
    holdout_path = resolve_path(paths["raw_holdout"])
    preds_path = resolve_path(paths["predictions_output"])
    model_path = resolve_path(paths["model_output"])
    report_path = resolve_path(paths["predictions_report"])

    assert holdout_path.exists()
    assert preds_path.exists()
    assert report_path.exists()

    holdout_df = pd.read_csv(holdout_path)
    preds_df = pd.read_csv(preds_path)
    validation = validate_predictions_df(preds_df, holdout_df)

    assert validation["passed"] is True
    assert validation["columns"] == ["record_id", "prediction"]
    assert validation["row_count"] == len(holdout_df)
    assert validation["unique_record_ids"] == len(holdout_df)
    assert validation["null_count"] == 0

    # Confirm serialized champion model produces identical predictions on holdout features
    champion_joblib = joblib.load(model_path)
    recomputed = generate_predictions_df(champion_joblib, holdout_df, feature_cols=feat_cols)
    np.testing.assert_allclose(
        preds_df["prediction"].to_numpy(dtype=float),
        recomputed["prediction"].to_numpy(dtype=float),
        atol=1e-4,
    )

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["model"]["champion_version"] == 2
    assert report["model"]["champion_run_id"] == str(champ_mv.run_id)
    assert report["output"]["passed"] is True
