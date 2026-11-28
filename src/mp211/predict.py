"""Champion batch inference and holdout prediction validation for MP211."""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient

from mp211.utils import compute_sha256, load_params, resolve_path

EXPECTED_OUTPUT_COLUMNS = ["record_id", "prediction"]


def generate_predictions_df(
    model: Any,
    holdout_df: pd.DataFrame,
    feature_cols: list[str],
    id_col: str = "record_id",
) -> pd.DataFrame:
    """Generate a two-column predictions DataFrame [record_id, prediction]."""
    if id_col not in holdout_df.columns:
        raise ValueError(f"Holdout DataFrame missing ID column '{id_col}'.")
    missing_features = [c for c in feature_cols if c not in holdout_df.columns]
    if missing_features:
        raise ValueError(f"Holdout DataFrame missing required features: {missing_features}")
    if "kg_sold_at_auction" in feature_cols:
        raise ValueError("Leaking column 'kg_sold_at_auction' must never be used for inference.")

    X_holdout = holdout_df[feature_cols].copy()
    raw_preds = np.asarray(model.predict(X_holdout), dtype=float)
    if raw_preds.shape != (len(holdout_df),):
        raise ValueError(
            f"Prediction count mismatch: expected ({len(holdout_df)},), got {raw_preds.shape}"
        )

    return pd.DataFrame(
        {
            "record_id": holdout_df[id_col].astype(str).to_numpy(),
            "prediction": np.round(raw_preds, 4),
        },
        columns=EXPECTED_OUTPUT_COLUMNS,
    )


def validate_predictions_df(
    preds_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    id_col: str = "record_id",
) -> dict[str, Any]:
    """Validate schema, row count, ID integrity, and finite numeric predictions."""
    actual_cols = list(preds_df.columns)
    if actual_cols != EXPECTED_OUTPUT_COLUMNS:
        raise ValueError(
            f"Invalid prediction columns: expected {EXPECTED_OUTPUT_COLUMNS}, got {actual_cols}"
        )

    if len(preds_df) != len(holdout_df):
        raise ValueError(
            f"Row count mismatch: holdout has {len(holdout_df)} rows, predictions has {len(preds_df)}"
        )

    if preds_df["record_id"].isna().any():
        raise ValueError("Missing (null) record_id values in predictions.")
    if preds_df["record_id"].duplicated().any():
        raise ValueError("Duplicate record_id values found in predictions.")

    expected_ids = holdout_df[id_col].astype(str).tolist()
    actual_ids = preds_df["record_id"].astype(str).tolist()
    if actual_ids != expected_ids:
        if set(actual_ids) != set(expected_ids):
            raise ValueError("Prediction record_id set does not match holdout record_id set.")
        raise ValueError("Prediction record_id ordering does not match holdout ordering.")

    if preds_df["prediction"].isna().any():
        raise ValueError("Null/NaN predictions detected.")
    if not pd.api.types.is_numeric_dtype(preds_df["prediction"]):
        raise ValueError(f"Prediction column is not numeric: dtype={preds_df['prediction'].dtype}")

    values = preds_df["prediction"].to_numpy(dtype=float)
    if not np.all(np.isfinite(values)):
        raise ValueError("Non-finite (inf/-inf/nan) predictions detected.")

    return {
        "passed": True,
        "columns": actual_cols,
        "row_count": int(len(preds_df)),
        "unique_record_ids": int(preds_df["record_id"].nunique()),
        "null_count": int(preds_df.isna().sum().sum()),
        "min_prediction": round(float(np.min(values)), 4),
        "median_prediction": round(float(np.median(values)), 4),
        "mean_prediction": round(float(np.mean(values)), 4),
        "max_prediction": round(float(np.max(values)), 4),
        "negative_prediction_count": int(np.sum(values < 0.0)),
    }


def run_holdout_predictions(params_path: str | Path = "params.yaml") -> dict[str, Any]:
    """Load MLflow @champion model, predict holdout_features.csv, validate, and report."""
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    params = load_params(params_path)

    proj = params["project"]
    paths = params["paths"]
    feats = params["features"]
    mlflow_cfg = params["mlflow"]

    feature_cols = list(feats["numeric"]) + list(feats["categorical"])
    id_col = proj["id_column"]

    holdout_path = resolve_path(paths["raw_holdout"])
    output_path = resolve_path(paths["predictions_output"])
    model_joblib_path = resolve_path(paths["model_output"])
    report_path = resolve_path(
        paths.get("predictions_report", "reports/holdout_predictions_report.json")
    )

    holdout_sha_before = compute_sha256(holdout_path)
    holdout_df = pd.read_csv(holdout_path)

    tracking_uri = str(mlflow_cfg["tracking_uri"])
    registered_model_name = str(mlflow_cfg["registered_model_name"])
    champion_alias = str(mlflow_cfg["champion_alias"])

    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    champ_mv = client.get_model_version_by_alias(registered_model_name, champion_alias)
    champion_uri = f"models:/{registered_model_name}@{champion_alias}"
    champion_model = mlflow.sklearn.load_model(champion_uri)

    # Generate predictions using the registered @champion model
    preds_df = generate_predictions_df(
        model=champion_model,
        holdout_df=holdout_df,
        feature_cols=feature_cols,
        id_col=id_col,
    )

    # Cross-check exact numerical parity with serialized models/model.joblib
    joblib_model = joblib.load(model_joblib_path)
    joblib_preds = generate_predictions_df(
        model=joblib_model,
        holdout_df=holdout_df,
        feature_cols=feature_cols,
        id_col=id_col,
    )
    max_parity_diff = float(
        np.max(
            np.abs(
                preds_df["prediction"].to_numpy(dtype=float)
                - joblib_preds["prediction"].to_numpy(dtype=float)
            )
        )
    )
    if max_parity_diff > 1e-6:
        raise ValueError(
            f"Mismatch between MLflow @champion and models/model.joblib: max diff = {max_parity_diff}"
        )

    # Save exact two-column CSV with no index
    output_path.parent.mkdir(parents=True, exist_ok=True)
    preds_df.to_csv(output_path, index=False)

    # Independently read the written CSV back from disk and validate it
    reloaded_df = pd.read_csv(output_path)
    validation = validate_predictions_df(reloaded_df, holdout_df, id_col=id_col)

    holdout_sha_after = compute_sha256(holdout_path)
    assert holdout_sha_before == holdout_sha_after, "Holdout file hash changed unexpectedly!"

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": {
            "tracking_uri": tracking_uri,
            "registered_model_name": registered_model_name,
            "champion_alias": champion_alias,
            "champion_version": int(champ_mv.version),
            "champion_run_id": str(champ_mv.run_id),
            "model_uri": champion_uri,
            "joblib_parity_max_diff": max_parity_diff,
        },
        "input": {
            "holdout_path": str(paths["raw_holdout"]),
            "holdout_rows": int(len(holdout_df)),
            "holdout_sha256": holdout_sha_after,
            "features_used": feature_cols,
        },
        "output": {
            "predictions_path": str(paths["predictions_output"]),
            "predictions_sha256": compute_sha256(output_path),
            **validation,
        },
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def run_cli() -> None:
    """CLI entrypoint for Phase 11 final holdout predictions."""
    parser = argparse.ArgumentParser(description="MP211 champion holdout predictions")
    parser.add_argument("--params", default="params.yaml", help="Path to params.yaml")
    args = parser.parse_args()

    report = run_holdout_predictions(args.params)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    run_cli()
