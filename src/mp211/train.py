"""Model training, cross-validation comparison, MLflow tracking, and registry for MP211."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from mp211.utils import compute_sha256, load_params, resolve_path


def build_preprocessor(
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> ColumnTransformer:
    """Create a leak-free preprocessing transformer for numeric and categorical features."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, list(numeric_cols)),
            ("cat", categorical_pipeline, list(categorical_cols)),
        ],
        remainder="drop",
    )


def build_estimator(
    model_name: str,
    model_params: dict[str, Any],
    random_state: int,
) -> Any:
    """Instantiate a configured scikit-learn regressor by name."""
    cfg = dict(model_params)
    if model_name == "ridge":
        return Ridge(**cfg)
    if model_name == "random_forest":
        return RandomForestRegressor(**cfg, random_state=random_state, n_jobs=-1)
    if model_name == "gradient_boosting":
        return GradientBoostingRegressor(**cfg, random_state=random_state)
    if model_name == "hist_gradient_boosting":
        return HistGradientBoostingRegressor(**cfg, random_state=random_state)
    raise ValueError(f"Unsupported model_name: {model_name!r}")


def build_model_pipeline(
    model_name: str,
    model_params: dict[str, Any],
    numeric_cols: list[str],
    categorical_cols: list[str],
    random_state: int,
) -> Pipeline:
    """Build a complete preprocessing + regression Pipeline."""
    preprocessor = build_preprocessor(numeric_cols, categorical_cols)
    estimator = build_estimator(model_name, model_params, random_state=random_state)
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", estimator),
        ]
    )


def load_clean_training_data(
    params: dict[str, Any],
) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Load the cleaned training dataset and enforce zero-leakage feature selection."""
    clean_path = resolve_path(params["paths"]["processed_train"])
    if not clean_path.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found at {clean_path}. Run `python -m mp211.data --clean` first."
        )

    df = pd.read_csv(clean_path)
    numeric_cols = list(params["features"]["numeric"])
    categorical_cols = list(params["features"]["categorical"])
    feature_cols = numeric_cols + categorical_cols
    target_col = params["project"]["target_column"]

    if "kg_sold_at_auction" in df.columns:
        raise ValueError("Leaking column 'kg_sold_at_auction' found in cleaned training dataset!")
    if "kg_sold_at_auction" in feature_cols:
        raise ValueError("Leaking column 'kg_sold_at_auction' must never be in model features!")

    missing = [c for c in [*feature_cols, target_col] if c not in df.columns]
    if missing:
        raise ValueError(f"Cleaned training dataset missing columns: {missing}")

    X = df[feature_cols].copy()
    y = df[target_col].astype(float).copy()
    return X, y, feature_cols


def evaluate_candidate(
    model_name: str,
    model_params: dict[str, Any],
    X: pd.DataFrame,
    y: pd.Series,
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    y_train: pd.Series,
    y_val: pd.Series,
    numeric_cols: list[str],
    categorical_cols: list[str],
    cv_folds: int,
    random_state: int,
) -> tuple[Pipeline, dict[str, float]]:
    """Evaluate a candidate pipeline via holdout split and k-fold CV, then fit on full data."""
    split_pipeline = build_model_pipeline(
        model_name=model_name,
        model_params=model_params,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        random_state=random_state,
    )
    split_pipeline.fit(X_train, y_train)
    val_preds = split_pipeline.predict(X_val)

    val_mae = float(mean_absolute_error(y_val, val_preds))
    val_rmse = float(root_mean_squared_error(y_val, val_preds))
    val_r2 = float(r2_score(y_val, val_preds))

    cv = KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    cv_pipeline = build_model_pipeline(
        model_name=model_name,
        model_params=model_params,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        random_state=random_state,
    )
    cv_scores = -cross_val_score(
        cv_pipeline,
        X,
        y,
        cv=cv,
        scoring="neg_mean_absolute_error",
    )
    cv_mae_mean = float(np.mean(cv_scores))
    cv_mae_std = float(np.std(cv_scores))

    # Refit winning-ready pipeline on 100% of cleaned training rows
    full_pipeline = build_model_pipeline(
        model_name=model_name,
        model_params=model_params,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        random_state=random_state,
    )
    full_pipeline.fit(X, y)
    train_full_mae = float(mean_absolute_error(y, full_pipeline.predict(X)))

    metrics = {
        "val_mae": round(val_mae, 4),
        "val_rmse": round(val_rmse, 4),
        "val_r2": round(val_r2, 4),
        "cv_mae_mean": round(cv_mae_mean, 4),
        "cv_mae_std": round(cv_mae_std, 4),
        "train_full_mae": round(train_full_mae, 4),
    }
    return full_pipeline, metrics


def train_and_track(params_path: str | Path = "params.yaml") -> dict[str, Any]:
    """Run all candidate v1 experiments, track in MLflow, register v1, and save champion."""
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    params = load_params(params_path)

    numeric_cols = list(params["features"]["numeric"])
    categorical_cols = list(params["features"]["categorical"])
    train_cfg = params["training"]
    mlflow_cfg = params["mlflow"]
    paths = params["paths"]

    random_state = int(train_cfg["random_state"])
    val_size = float(train_cfg["validation_size"])
    cv_folds = int(train_cfg["cv_folds"])
    models_cfg: dict[str, dict[str, Any]] = train_cfg["models"]

    raw_train_path = resolve_path(paths["raw_train"])
    data_sha256 = compute_sha256(raw_train_path)

    X, y, feature_cols = load_clean_training_data(params)
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=val_size,
        random_state=random_state,
    )

    tracking_uri = str(mlflow_cfg["tracking_uri"])
    experiment_name = str(mlflow_cfg["experiment_name"])
    registered_model_name = str(mlflow_cfg["registered_model_name"])
    champion_alias = str(mlflow_cfg["champion_alias"])

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    client = MlflowClient(tracking_uri=tracking_uri)

    runs: list[dict[str, Any]] = []
    fitted_pipelines: dict[str, Pipeline] = {}
    input_example = X.head(5)

    for model_name, model_params in models_cfg.items():
        pipeline, metrics = evaluate_candidate(
            model_name=model_name,
            model_params=model_params,
            X=X,
            y=y,
            X_train=X_train,
            X_val=X_val,
            y_train=y_train,
            y_val=y_val,
            numeric_cols=numeric_cols,
            categorical_cols=categorical_cols,
            cv_folds=cv_folds,
            random_state=random_state,
        )

        with mlflow.start_run(run_name=f"v1_{model_name}") as run:
            log_params_dict: dict[str, Any] = {
                "data_sha256": data_sha256,
                "model_stage": "v1",
                "model_type": model_name,
                "random_state": random_state,
                "validation_size": val_size,
                "cv_folds": cv_folds,
                "n_train_rows_full": len(X),
                "n_train_split": len(X_train),
                "n_val_split": len(X_val),
                "features": ",".join(feature_cols),
            }
            for k, v in model_params.items():
                log_params_dict[f"hp_{k}"] = v

            mlflow.log_params(log_params_dict)
            mlflow.log_metrics(metrics)

            model_info = mlflow.sklearn.log_model(
                sk_model=pipeline,
                name="model",
                serialization_format="cloudpickle",
                input_example=input_example,
            )

            run_record = {
                "model_name": model_name,
                "run_id": run.info.run_id,
                "model_uri": model_info.model_uri,
                "hyperparameters": dict(model_params),
                "metrics": metrics,
            }
            runs.append(run_record)
            fitted_pipelines[run.info.run_id] = pipeline

    # Select best v1 model strictly by lowest 5-fold cross-validation MAE
    best_run = min(runs, key=lambda r: (r["metrics"]["cv_mae_mean"], r["metrics"]["val_mae"]))
    best_run_id = best_run["run_id"]
    best_pipeline = fitted_pipelines[best_run_id]

    mv = mlflow.register_model(
        model_uri=best_run["model_uri"],
        name=registered_model_name,
    )
    client.set_registered_model_alias(
        name=registered_model_name,
        alias=champion_alias,
        version=str(mv.version),
    )

    model_output_path = resolve_path(paths["model_output"])
    model_output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, model_output_path)

    report = {
        "tracking_uri": tracking_uri,
        "experiment_name": experiment_name,
        "registered_model_name": registered_model_name,
        "registered_version": int(mv.version),
        "champion_alias": champion_alias,
        "best_model_name": best_run["model_name"],
        "best_run_id": best_run_id,
        "best_metrics": best_run["metrics"],
        "data_sha256": data_sha256,
        "features": feature_cols,
        "target": params["project"]["target_column"],
        "model_output_path": str(model_output_path),
        "runs": runs,
    }

    report_path = resolve_path(paths.get("training_report", "reports/training_metrics.json"))
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return report


def run_cli() -> None:
    """CLI entrypoint for Phase 5 model training and MLflow tracking."""
    parser = argparse.ArgumentParser(description="MP211 v1 training and MLflow tracking")
    parser.add_argument("--params", default="params.yaml", help="Path to params.yaml")
    args = parser.parse_args()

    report = train_and_track(args.params)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    run_cli()
