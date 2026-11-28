"""Drift monitoring (10-bin PSI), per-harbour MAE, and chronological v2 retraining for MP211."""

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
from sklearn.metrics import mean_absolute_error

from mp211.train import build_model_pipeline
from mp211.utils import compute_sha256, load_params, resolve_path


def compute_psi(
    expected: np.ndarray | pd.Series,
    actual: np.ndarray | pd.Series,
    bins: int = 10,
    epsilon: float = 1e-6,
) -> dict[str, Any]:
    """Compute Population Stability Index (PSI) between reference and actual arrays.

    Uses `bins` quantile-based bins derived strictly from `expected` (falling back
    to equal-width bins if duplicate quantile edges occur), with outer bounds
    extended to (-inf, +inf) so out-of-range comparison values are counted cleanly
    and zero-frequency bins are protected with `epsilon`.
    """
    if bins < 2:
        raise ValueError(f"bins must be >= 2, got {bins}")
    if epsilon <= 0:
        raise ValueError(f"epsilon must be > 0, got {epsilon}")

    exp_arr = np.asarray(expected, dtype=float)
    act_arr = np.asarray(actual, dtype=float)
    exp_arr = exp_arr[np.isfinite(exp_arr)]
    act_arr = act_arr[np.isfinite(act_arr)]

    if len(exp_arr) == 0 or len(act_arr) == 0:
        raise ValueError("Both expected and actual arrays must contain finite values.")

    exp_min, exp_max = float(np.min(exp_arr)), float(np.max(exp_arr))
    if exp_min == exp_max:
        # Constant reference feature: construct exact `bins` synthetic edges around constant
        edges = np.linspace(exp_min - 1.0, exp_max + 1.0, bins + 1)
        binning_strategy = "constant_fallback"
    else:
        quantile_edges = np.quantile(exp_arr, np.linspace(0.0, 1.0, bins + 1))
        if len(np.unique(quantile_edges)) == bins + 1:
            edges = quantile_edges.astype(float)
            binning_strategy = "quantile"
        else:
            edges = np.linspace(exp_min, exp_max, bins + 1)
            binning_strategy = "equal_width_fallback"

    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp_arr, bins=edges)
    act_counts, _ = np.histogram(act_arr, bins=edges)

    exp_pct_raw = exp_counts / float(len(exp_arr))
    act_pct_raw = act_counts / float(len(act_arr))

    exp_pct = np.where(exp_pct_raw == 0.0, epsilon, exp_pct_raw)
    act_pct = np.where(act_pct_raw == 0.0, epsilon, act_pct_raw)

    psi_components = (act_pct - exp_pct) * np.log(act_pct / exp_pct)
    psi_value = float(np.sum(psi_components))

    return {
        "psi": psi_value,
        "bins": int(len(exp_counts)),
        "binning_strategy": binning_strategy,
        "zero_expected_bins": int(np.sum(exp_counts == 0)),
        "zero_actual_bins": int(np.sum(act_counts == 0)),
        "expected_counts": [int(c) for c in exp_counts],
        "actual_counts": [int(c) for c in act_counts],
    }


def compute_numeric_psi(
    reference_df: pd.DataFrame,
    comparison_df: pd.DataFrame,
    numeric_cols: list[str],
    target_col: str = "catch_kg",
    bins: int = 10,
    epsilon: float = 1e-6,
) -> dict[str, Any]:
    """Compute PSI for every numeric prediction feature and identify the most drifted."""
    if target_col in numeric_cols:
        raise ValueError(f"Target column '{target_col}' must not be included in feature PSI.")
    if "kg_sold_at_auction" in numeric_cols:
        raise ValueError("Leaking column 'kg_sold_at_auction' must not be included in feature PSI.")

    psi_values: dict[str, float] = {}
    psi_details: dict[str, dict[str, Any]] = {}
    for col in numeric_cols:
        if col not in reference_df.columns or col not in comparison_df.columns:
            raise ValueError(f"Numeric feature '{col}' missing from reference or comparison DataFrame.")
        detail = compute_psi(
            reference_df[col],
            comparison_df[col],
            bins=bins,
            epsilon=epsilon,
        )
        psi_values[col] = round(detail["psi"], 4)
        psi_details[col] = {
            **detail,
            "psi_exact": detail["psi"],
            "psi": round(detail["psi"], 4),
        }

    most_drifted = max(psi_details, key=lambda c: psi_details[c]["psi_exact"])
    return {
        "bins": int(bins),
        "epsilon": float(epsilon),
        "psi": psi_values,
        "most_drifted_feature": most_drifted,
        "details": psi_details,
    }


def evaluate_mae_by_group(
    df: pd.DataFrame,
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    group_col: str,
    expected_groups: list[str],
) -> dict[str, Any]:
    """Evaluate overall MAE and per-group MAE, safely handling missing or unexpected groups."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    overall_mae = float(mean_absolute_error(y_true_arr, y_pred_arr))

    group_series = df[group_col]
    missing_mask = group_series.isna()
    missing_group_rows = int(missing_mask.sum())

    mae_by_group: dict[str, float | None] = {}
    counts_by_group: dict[str, int] = {}
    mean_error_by_group: dict[str, float | None] = {}

    for grp in expected_groups:
        mask = (group_series == grp).to_numpy()
        cnt = int(np.sum(mask))
        counts_by_group[grp] = cnt
        if cnt == 0:
            mae_by_group[grp] = None
            mean_error_by_group[grp] = None
        else:
            mae_by_group[grp] = round(float(mean_absolute_error(y_true_arr[mask], y_pred_arr[mask])), 4)
            mean_error_by_group[grp] = round(float(np.mean(y_pred_arr[mask] - y_true_arr[mask])), 4)

    expected_set = set(expected_groups)
    unexpected_groups: dict[str, dict[str, Any]] = {}
    observed_non_null = group_series.dropna().unique().tolist()
    for val in observed_non_null:
        if str(val) not in expected_set:
            mask = (group_series == val).to_numpy()
            unexpected_groups[str(val)] = {
                "count": int(np.sum(mask)),
                "mae": round(float(mean_absolute_error(y_true_arr[mask], y_pred_arr[mask])), 4),
            }

    valid_groups = {g: m for g, m in mae_by_group.items() if m is not None}
    worst_group = max(valid_groups, key=valid_groups.get) if valid_groups else None

    return {
        "overall_mae": round(overall_mae, 4),
        "mae_by_group": mae_by_group,
        "counts_by_group": counts_by_group,
        "mean_error_by_group": mean_error_by_group,
        "worst_served_group": worst_group,
        "missing_group_rows": missing_group_rows,
        "unexpected_groups": unexpected_groups,
    }


def chronological_split(
    df: pd.DataFrame,
    date_col: str = "date",
    train_fraction: float = 0.7,
    id_col: str | None = "record_id",
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Sort DataFrame chronologically and split into first `train_fraction` and remaining rows."""
    if not (0.0 < train_fraction < 1.0):
        raise ValueError(f"train_fraction must be in (0, 1), got {train_fraction}")
    if date_col not in df.columns:
        raise ValueError(f"Date column '{date_col}' not found in DataFrame.")

    sort_cols = [date_col, id_col] if id_col and id_col in df.columns else [date_col]
    ordered = df.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

    split_idx = int(len(ordered) * train_fraction)
    if split_idx <= 0 or split_idx >= len(ordered):
        raise ValueError(f"Invalid chronological split index {split_idx} for {len(ordered)} rows.")

    train_part = ordered.iloc[:split_idx].copy().reset_index(drop=True)
    eval_part = ordered.iloc[split_idx:].copy().reset_index(drop=True)

    # Guarantee zero leakage between train and evaluation subsets
    if id_col and id_col in ordered.columns:
        overlap = set(train_part[id_col]).intersection(set(eval_part[id_col]))
        if overlap:
            raise ValueError(f"Overlapping IDs between train and eval splits: {overlap}")

    if str(train_part[date_col].max()) > str(eval_part[date_col].min()):
        raise ValueError("Chronological ordering violated between train and eval splits.")

    metadata = {
        "total_rows": int(len(ordered)),
        "train_fraction": float(train_fraction),
        "train_rows": int(len(train_part)),
        "eval_rows": int(len(eval_part)),
        "train_date_min": str(train_part[date_col].min()),
        "train_date_max": str(train_part[date_col].max()),
        "eval_date_min": str(eval_part[date_col].min()),
        "eval_date_max": str(eval_part[date_col].max()),
    }
    return train_part, eval_part, metadata


def decide_promotion(
    mae_v1: float,
    mae_v2: float,
    improvement_ratio: float = 0.95,
) -> dict[str, Any]:
    """Apply the client promotion gate: promote v2 iff mae_v2 <= improvement_ratio * mae_v1."""
    threshold = float(improvement_ratio) * float(mae_v1)
    promoted = bool(float(mae_v2) <= threshold)
    relative_reduction_pct = (
        ((float(mae_v1) - float(mae_v2)) / float(mae_v1)) * 100.0 if mae_v1 > 0 else 0.0
    )
    decision = "promote" if promoted else "keep"
    if promoted:
        reason = (
            f"v2 check MAE ({mae_v2:.4f}) <= {improvement_ratio:.2f} * v1 check MAE "
            f"({threshold:.4f}); achieved {relative_reduction_pct:.2f}% MAE reduction."
        )
    else:
        reason = (
            f"v2 check MAE ({mae_v2:.4f}) > {improvement_ratio:.2f} * v1 check MAE "
            f"({threshold:.4f}); {relative_reduction_pct:.2f}% reduction did not meet 5% threshold."
        )

    return {
        "promoted": promoted,
        "decision": decision,
        "mae_v1_on_check": round(float(mae_v1), 4),
        "mae_v2_on_check": round(float(mae_v2), 4),
        "promotion_threshold_mae": round(threshold, 4),
        "improvement_ratio": float(improvement_ratio),
        "relative_reduction_pct": round(relative_reduction_pct, 2),
        "reason": reason,
    }


def _update_findings_yaml(
    findings_path: Path,
    psi_values: dict[str, float],
    most_drifted_feature: str,
    mae_by_group: dict[str, float | None],
    worst_served_group: str | None,
    mae_v1_on_check: float,
    mae_v2_on_check: float,
    decision: str,
    champion_version: int,
) -> None:
    """Update tracking.champion_version and the monitoring section in reports/findings.yaml."""
    text = findings_path.read_text(encoding="utf-8")
    lines = text.splitlines()

    new_lines: list[str] = []
    in_monitoring = False
    for line in lines:
        if line.startswith("monitoring:"):
            in_monitoring = True
            break
        if line.strip().startswith("champion_version:"):
            new_lines.append(f"  champion_version: {int(champion_version)}")
        else:
            new_lines.append(line)

    if not in_monitoring:
        raise ValueError(f"Could not find 'monitoring:' section in {findings_path}")

    monitoring_block = [
        "monitoring:",
        "  psi:                     # cleaned train.csv vs later.csv, 10 bins",
        f"    trip_hours: {psi_values['trip_hours']}",
        f"    distance_from_shore_km: {psi_values['distance_from_shore_km']}",
        f"    crew: {psi_values['crew']}",
        f"    wave_height_m: {psi_values['wave_height_m']}",
        f"    water_temp_c: {psi_values['water_temp_c']}",
        f"    net_length_m: {psi_values['net_length_m']}",
        f'  most_drifted_feature: "{most_drifted_feature}"',
        "  mae_by_group:            # v1 on later.csv, per value of harbour",
        f"    'North Jetty': {mae_by_group['North Jetty']}",
        f"    'South Jetty': {mae_by_group['South Jetty']}",
        f"    'Lagoon': {mae_by_group['Lagoon']}",
        f'  worst_served_group: "{worst_served_group}"',
        f"  mae_v1_on_check: {mae_v1_on_check}    # v1 on the last 30% of later.csv (by date)",
        f"  mae_v2_on_check: {mae_v2_on_check}    # v2 on the same rows",
        f'  decision: "{decision}"           # promote or keep',
    ]

    updated_text = "\n".join(new_lines + monitoring_block) + "\n"
    findings_path.write_text(updated_text, encoding="utf-8")


def run_monitoring_and_retraining(params_path: str | Path = "params.yaml") -> dict[str, Any]:
    """Execute full Phase 10 drift monitoring, per-harbour evaluation, v2 retraining, and gating."""
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    params = load_params(params_path)

    proj = params["project"]
    paths = params["paths"]
    feats = params["features"]
    train_cfg = params["training"]
    mlflow_cfg = params["mlflow"]
    mon_cfg = params["monitoring"]

    numeric_cols = list(feats["numeric"])
    categorical_cols = list(feats["categorical"])
    feature_cols = numeric_cols + categorical_cols
    target_col = proj["target_column"]
    group_col = proj["group_column"]
    date_col = proj["date_column"]
    id_col = proj["id_column"]

    psi_bins = int(mon_cfg["psi_bins"])
    psi_epsilon = float(mon_cfg.get("psi_epsilon", 1e-6))
    later_train_fraction = float(mon_cfg["later_train_fraction"])
    improvement_ratio = float(mon_cfg["promotion_improvement_ratio"])
    expected_harbours = list(mon_cfg["harbours"])
    random_state = int(train_cfg["random_state"])

    raw_train_path = resolve_path(paths["raw_train"])
    clean_train_path = resolve_path(paths["processed_train"])
    later_path = resolve_path(paths["raw_later"])

    data_sha256 = compute_sha256(raw_train_path)
    later_sha256 = compute_sha256(later_path)

    train_clean_df = pd.read_csv(clean_train_path)
    later_df = pd.read_csv(later_path)

    if "kg_sold_at_auction" in train_clean_df.columns:
        raise ValueError("Leaking column 'kg_sold_at_auction' found in cleaned training data!")

    # Load v1 model explicitly from MLflow Model Registry Version 1 (preserves v1 immutability)
    tracking_uri = str(mlflow_cfg["tracking_uri"])
    experiment_name = str(mlflow_cfg["experiment_name"])
    registered_model_name = str(mlflow_cfg["registered_model_name"])
    champion_alias = str(mlflow_cfg["champion_alias"])

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    client = MlflowClient(tracking_uri=tracking_uri)

    v1_mv = client.get_model_version(registered_model_name, "1")
    v1_model = mlflow.sklearn.load_model(f"models:/{registered_model_name}/1")

    # Determine the exact v1 model family & hyperparameters from Phase 5 training report
    training_report_path = resolve_path(paths.get("training_report", "reports/training_metrics.json"))
    training_report = json.loads(training_report_path.read_text(encoding="utf-8"))
    v1_model_name = str(training_report["best_model_name"])
    v1_model_params = dict(train_cfg["models"][v1_model_name])

    # A. 10-bin PSI for all numeric features (cleaned train vs later)
    psi_result = compute_numeric_psi(
        reference_df=train_clean_df,
        comparison_df=later_df,
        numeric_cols=numeric_cols,
        target_col=target_col,
        bins=psi_bins,
        epsilon=psi_epsilon,
    )

    # B. Per-harbour v1 MAE on later.csv
    later_v1_preds = v1_model.predict(later_df[feature_cols])
    group_eval = evaluate_mae_by_group(
        df=later_df,
        y_true=later_df[target_col],
        y_pred=later_v1_preds,
        group_col=group_col,
        expected_groups=expected_harbours,
    )

    # C. Chronological 70/30 split of later.csv & retrain v2 on train_clean + first 70%
    later_train_70, later_check_30, split_meta = chronological_split(
        df=later_df,
        date_col=date_col,
        train_fraction=later_train_fraction,
        id_col=id_col,
    )

    # Strictly combine cleaned train.csv + first 70% of later.csv (ZERO eval rows!)
    combined_train_df = pd.concat(
        [
            train_clean_df[feature_cols + [target_col]],
            later_train_70[feature_cols + [target_col]],
        ],
        ignore_index=True,
    )
    assert len(combined_train_df) == len(train_clean_df) + len(later_train_70)

    v2_model = build_model_pipeline(
        model_name=v1_model_name,
        model_params=v1_model_params,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        random_state=random_state,
    )
    v2_model.fit(combined_train_df[feature_cols], combined_train_df[target_col].astype(float))

    # Evaluate v1 and v2 on the EXACT same final 30% of later.csv
    X_check = later_check_30[feature_cols]
    y_check = later_check_30[target_col].astype(float)

    mae_v1_check = float(mean_absolute_error(y_check, v1_model.predict(X_check)))
    mae_v2_check = float(mean_absolute_error(y_check, v2_model.predict(X_check)))

    # D. Promotion gate (v2_MAE <= 0.95 * v1_MAE)
    gate = decide_promotion(
        mae_v1=mae_v1_check,
        mae_v2=mae_v2_check,
        improvement_ratio=improvement_ratio,
    )

    # Log v2 retraining run in MLflow and register Version 2
    with mlflow.start_run(run_name=f"v2_retrain_{v1_model_name}") as run:
        log_params_dict: dict[str, Any] = {
            "data_sha256": data_sha256,
            "later_sha256": later_sha256,
            "model_stage": "v2",
            "model_type": v1_model_name,
            "random_state": random_state,
            "n_train_clean_rows": len(train_clean_df),
            "n_later_train_rows": len(later_train_70),
            "n_combined_train_rows": len(combined_train_df),
            "n_later_check_rows": len(later_check_30),
            "later_train_fraction": later_train_fraction,
            "psi_bins": psi_bins,
            "promotion_improvement_ratio": improvement_ratio,
            "promotion_decision": gate["decision"],
            "most_drifted_feature": psi_result["most_drifted_feature"],
            "worst_served_group": str(group_eval["worst_served_group"]),
            "features": ",".join(feature_cols),
        }
        for k, v in v1_model_params.items():
            log_params_dict[f"hp_{k}"] = v
        mlflow.log_params(log_params_dict)

        log_metrics_dict: dict[str, float] = {
            "mae_v1_on_later": group_eval["overall_mae"],
            "mae_v1_on_check": gate["mae_v1_on_check"],
            "mae_v2_on_check": gate["mae_v2_on_check"],
            "promotion_threshold_mae": gate["promotion_threshold_mae"],
            "relative_mae_reduction_pct": gate["relative_reduction_pct"],
        }
        for h_name, h_mae in group_eval["mae_by_group"].items():
            if h_mae is not None:
                safe_key = h_name.lower().replace(" ", "_")
                log_metrics_dict[f"mae_v1_{safe_key}"] = float(h_mae)
        for col, psi_val in psi_result["psi"].items():
            log_metrics_dict[f"psi_{col}"] = float(psi_val)
        mlflow.log_metrics(log_metrics_dict)

        model_info = mlflow.sklearn.log_model(
            sk_model=v2_model,
            name="model",
            serialization_format="cloudpickle",
            input_example=combined_train_df[feature_cols].head(5),
        )
        v2_run_id = run.info.run_id
        v2_model_uri = model_info.model_uri

    # Register v2 as a new version in MLflow Model Registry (v1 remains intact as Version 1)
    v2_mv = mlflow.register_model(model_uri=v2_model_uri, name=registered_model_name)
    v2_version = int(v2_mv.version)

    model_output_path = resolve_path(paths["model_output"])
    if gate["promoted"]:
        client.set_registered_model_alias(
            name=registered_model_name,
            alias=champion_alias,
            version=str(v2_version),
        )
        champion_version = v2_version
        model_output_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(v2_model, model_output_path)
    else:
        # Retain v1 as champion alias and leave models/model.joblib unchanged
        champion_version = int(v1_mv.version)

    # Update reports/findings.yaml with actual measured monitoring values & champion version
    findings_path = resolve_path(paths["findings"])
    _update_findings_yaml(
        findings_path=findings_path,
        psi_values=psi_result["psi"],
        most_drifted_feature=psi_result["most_drifted_feature"],
        mae_by_group=group_eval["mae_by_group"],
        worst_served_group=group_eval["worst_served_group"],
        mae_v1_on_check=gate["mae_v1_on_check"],
        mae_v2_on_check=gate["mae_v2_on_check"],
        decision=gate["decision"],
        champion_version=champion_version,
    )

    report = {
        "data_sha256": data_sha256,
        "later_sha256": later_sha256,
        "psi_analysis": psi_result,
        "v1_later_evaluation": group_eval,
        "chronological_split": split_meta,
        "retraining": {
            "model_type": v1_model_name,
            "hyperparameters": v1_model_params,
            "train_clean_rows": int(len(train_clean_df)),
            "later_train_70_rows": int(len(later_train_70)),
            "combined_v2_train_rows": int(len(combined_train_df)),
            "later_check_30_rows": int(len(later_check_30)),
            "v1_run_id": str(v1_mv.run_id),
            "v1_version": int(v1_mv.version),
            "v2_run_id": v2_run_id,
            "v2_version": v2_version,
        },
        "promotion_gate": gate,
        "registry_state": {
            "tracking_uri": tracking_uri,
            "experiment_name": experiment_name,
            "registered_model_name": registered_model_name,
            "champion_alias": champion_alias,
            "champion_version": champion_version,
            "model_output_path": str(model_output_path),
        },
    }

    report_path = resolve_path(paths.get("monitoring_report", "reports/monitoring_report.json"))
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return report


def run_cli() -> None:
    """CLI entrypoint for Phase 10 monitoring and retraining."""
    parser = argparse.ArgumentParser(description="MP211 drift monitoring and v2 retraining")
    parser.add_argument("--params", default="params.yaml", help="Path to params.yaml")
    args = parser.parse_args()

    report = run_monitoring_and_retraining(args.params)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    run_cli()
