"""Reproducible data-quality investigation and cleaning pipeline for MP211."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mp211.utils import compute_sha256, load_params, resolve_path


def _canonicalize_token(value: str) -> str:
    """Normalize whitespace, casing, and spaces for category matching."""
    cleaned = value.strip().lower()
    cleaned = re.sub(r"\s+", "_", cleaned)
    return cleaned


def build_spelling_map(
    raw_values: list[str],
    canonical_levels: list[str],
) -> dict[str, str]:
    """Map raw categorical strings to canonical levels deterministically."""
    norm_to_canonical = {_canonicalize_token(lvl): lvl for lvl in canonical_levels}
    mapping: dict[str, str] = {}

    for raw in raw_values:
        if raw in canonical_levels:
            mapping[raw] = raw
            continue

        norm = _canonicalize_token(str(raw))
        if norm in norm_to_canonical:
            mapping[raw] = norm_to_canonical[norm]
            continue

        # Handle trailing-dot abbreviations such as "mot.", "tra.", "cou."
        if norm.endswith("."):
            prefix = norm[:-1]
            matches = [
                lvl
                for norm_lvl, lvl in norm_to_canonical.items()
                if norm_lvl.startswith(prefix)
            ]
            if len(matches) == 1:
                mapping[raw] = matches[0]
                continue

        raise ValueError(
            f"Cannot map categorical value {raw!r} to canonical levels {canonical_levels}"
        )

    return mapping


def detect_leaking_column(
    train_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    target_col: str,
    corr_threshold: float = 0.90,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Detect post-outcome leaking columns missing from holdout features."""
    extra_cols = [
        col
        for col in train_df.columns
        if col not in holdout_df.columns and col != target_col
    ]
    candidates: list[dict[str, Any]] = []
    for col in extra_cols:
        if pd.api.types.is_numeric_dtype(train_df[col]):
            spearman = float(train_df[col].corr(train_df[target_col], method="spearman"))
            q95 = float(train_df[target_col].quantile(0.95))
            bulk_mask = train_df[target_col] <= q95 * 1.5
            pearson_bulk = float(
                train_df.loc[bulk_mask, col].corr(train_df.loc[bulk_mask, target_col])
            )
            candidates.append(
                {
                    "column": col,
                    "missing_from_holdout": True,
                    "spearman_corr": round(spearman, 6),
                    "pearson_corr_bulk": round(pearson_bulk, 6),
                }
            )

    leaking = [c for c in candidates if abs(c["spearman_corr"]) >= corr_threshold]
    if leaking:
        best = max(leaking, key=lambda c: abs(c["spearman_corr"]))
        finding = {"present": True, "column": best["column"]}
    else:
        finding = {"present": False, "column": None}

    evidence = {"extra_columns_not_in_holdout": extra_cols, "candidates": candidates}
    return finding, evidence


def detect_unit_mixup(
    df: pd.DataFrame,
    numeric_cols: list[str],
    group_col: str,
    candidate_factors: list[float] | None = None,
    tolerance: float = 0.15,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Detect whether one group recorded a numeric column in a different unit."""
    factors = candidate_factors or [10, 12, 60, 100, 1000]
    group_stats: dict[str, Any] = {}
    matches: list[dict[str, Any]] = []

    for col in numeric_cols:
        grp = df.groupby(group_col)[col].agg(["count", "min", "mean", "median", "max"])
        group_stats[col] = {
            str(idx): {
                "count": int(row["count"]),
                "min": round(float(row["min"]), 4),
                "mean": round(float(row["mean"]), 4),
                "median": round(float(row["median"]), 4),
                "max": round(float(row["max"]), 4),
            }
            for idx, row in grp.iterrows()
        }

        if len(grp) < 2:
            continue

        medians = grp["median"]
        for g_val in grp.index:
            others = medians.drop(index=g_val)
            other_ref = float(others.median())
            if other_ref == 0:
                continue
            ratio = float(medians.loc[g_val]) / other_ref

            for factor in factors:
                if abs(ratio / factor - 1.0) <= tolerance:
                    matches.append(
                        {
                            "column": col,
                            "group_value": str(g_val),
                            "factor": int(factor) if float(factor).is_integer() else float(factor),
                            "observed_median_ratio": round(ratio, 4),
                            "relative_error": abs(ratio / factor - 1.0),
                        }
                    )
                elif abs(ratio * factor - 1.0) <= tolerance:
                    inv = round(1.0 / float(factor), 6)
                    matches.append(
                        {
                            "column": col,
                            "group_value": str(g_val),
                            "factor": inv,
                            "observed_median_ratio": round(ratio, 4),
                            "relative_error": abs(ratio * factor - 1.0),
                        }
                    )

    if matches:
        best = min(matches, key=lambda m: m["relative_error"])
        finding = {
            "present": True,
            "column": best["column"],
            "group_value": best["group_value"],
            "factor": best["factor"],
        }
    else:
        finding = {
            "present": False,
            "column": None,
            "group_value": None,
            "factor": None,
        }

    max_ratios = {}
    for col in numeric_cols:
        means = df.groupby(group_col)[col].mean()
        if means.min() > 0:
            max_ratios[col] = round(float(means.max() / means.min()), 4)

    evidence = {"max_to_min_group_mean_ratio": max_ratios, "group_stats": group_stats}
    return finding, evidence


def detect_sentinel_value(
    df: pd.DataFrame,
    numeric_cols: list[str],
    ref_df: pd.DataFrame | None = None,
    min_count: int = 5,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Detect repeated impossible sentinel codes (e.g., -1, -999, 999, 9999)."""
    known_sentinels = {-9999.0, -999.0, -99.0, -1.0, 999.0, 9999.0, 99999.0}
    candidates: list[dict[str, Any]] = []
    summaries: dict[str, Any] = {}

    for col in numeric_cols:
        series = df[col].dropna()
        q1, q3 = float(series.quantile(0.25)), float(series.quantile(0.75))
        iqr = q3 - q1
        vc = series.value_counts()

        ref_min = float(ref_df[col].min()) if ref_df is not None and col in ref_df.columns else None
        ref_max = float(ref_df[col].max()) if ref_df is not None and col in ref_df.columns else None

        summaries[col] = {
            "min": float(series.min()),
            "max": float(series.max()),
            "top_value": float(vc.index[0]),
            "top_count": int(vc.iloc[0]),
        }

        for val, cnt in vc.items():
            cnt_int = int(cnt)
            val_f = float(val)
            if cnt_int < min_count:
                break

            outside_ref = False
            if ref_min is not None and ref_max is not None:
                span = max(ref_max - ref_min, 1e-6)
                outside_ref = val_f < (ref_min - 0.5 * span) or val_f > (ref_max + 0.5 * span)

            extreme_iqr = iqr > 0 and (val_f < q1 - 5.0 * iqr or val_f > q3 + 5.0 * iqr)
            negative_when_ref_positive = ref_min is not None and ref_min > 0 and val_f < 0

            is_known_out_of_range = val_f in known_sentinels and (
                outside_ref or extreme_iqr or negative_when_ref_positive or val_f < 0
            )
            is_extreme_repeat = cnt_int >= max(min_count, 10) and (outside_ref or extreme_iqr)

            if is_known_out_of_range or is_extreme_repeat:
                clean_val: int | float = int(val_f) if val_f.is_integer() else val_f
                candidates.append(
                    {
                        "column": col,
                        "value": clean_val,
                        "count": cnt_int,
                    }
                )

    if candidates:
        best = max(candidates, key=lambda c: c["count"])
        finding = {
            "present": True,
            "column": best["column"],
            "value": best["value"],
            "count": best["count"],
        }
    else:
        finding = {"present": False, "column": None, "value": None, "count": None}

    evidence = {"column_summaries": summaries, "candidates": candidates}
    return finding, evidence


def detect_duplicate_rows(
    df: pd.DataFrame,
    id_col: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Detect exact duplicate rows (extra copies to remove)."""
    exact_dups = int(df.duplicated().sum())
    id_dups = int(df[id_col].duplicated().sum()) if id_col and id_col in df.columns else 0
    feature_cols = [c for c in df.columns if c != id_col]
    no_id_dups = int(df.duplicated(subset=feature_cols).sum())

    if exact_dups > 0:
        finding = {"present": True, "count": exact_dups}
    else:
        finding = {"present": False, "count": None}

    evidence = {
        "exact_duplicate_rows": exact_dups,
        "duplicate_record_ids": id_dups,
        "duplicates_ignoring_record_id": no_id_dups,
    }
    return finding, evidence


def detect_stuck_sensor(
    df: pd.DataFrame,
    numeric_cols: list[str],
    date_col: str,
    id_col: str | None = None,
    min_run_rows: int = 15,
    min_run_days: int = 5,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Detect a numeric column stuck at a constant value across a long run of days."""
    sort_cols = [date_col, id_col] if id_col and id_col in df.columns else [date_col]
    ordered = df.sort_values(sort_cols).reset_index(drop=True)

    longest_runs: dict[str, Any] = {}
    hits: list[dict[str, Any]] = []

    for col in numeric_cols:
        series = ordered[col]
        run_id = (series != series.shift()).cumsum()
        runs = ordered.groupby(run_id).agg(
            value=(col, "first"),
            row_count=(col, "size"),
            start_date=(date_col, "min"),
            end_date=(date_col, "max"),
            unique_days=(date_col, "nunique"),
        )
        top = runs.sort_values(["row_count", "unique_days"], ascending=False).iloc[0]
        top_info = {
            "value": float(top["value"]),
            "row_count": int(top["row_count"]),
            "unique_days": int(top["unique_days"]),
            "start_date": str(top["start_date"]),
            "end_date": str(top["end_date"]),
        }
        longest_runs[col] = top_info

        if top_info["row_count"] >= min_run_rows and top_info["unique_days"] >= min_run_days:
            hits.append({"column": col, **top_info})

    if hits:
        best = max(hits, key=lambda h: (h["row_count"], h["unique_days"]))
        finding = {
            "present": True,
            "column": best["column"],
            "start_date": best["start_date"],
            "end_date": best["end_date"],
        }
    else:
        finding = {
            "present": False,
            "column": None,
            "start_date": None,
            "end_date": None,
        }

    evidence = {
        "min_run_rows_threshold": min_run_rows,
        "min_run_days_threshold": min_run_days,
        "longest_consecutive_run_per_column": longest_runs,
    }
    return finding, evidence


def detect_target_typos(
    df: pd.DataFrame,
    target_col: str,
    factor: float = 10.0,
    max_tail_fraction: float = 0.05,
    min_gap_ratio: float = 1.8,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Detect 10x extra-zero target typos purely from the sorted target distribution."""
    clean_series = df[target_col].dropna()
    vals = np.sort(clean_series.to_numpy(dtype=float))
    n = len(vals)
    if n < 10:
        return {"present": False, "count": None}, {"reason": "too_few_rows"}

    median_val = float(np.median(vals))
    start_idx = max(1, int(np.floor(n * (1.0 - max_tail_fraction)))) - 1

    best_split: int | None = None
    best_ratio = 0.0
    for idx in range(start_idx, n - 1):
        low, high = vals[idx], vals[idx + 1]
        if low <= 0:
            continue
        gap_ratio = high / low
        if gap_ratio >= min_gap_ratio and high >= 2.0 * median_val:
            if gap_ratio > best_ratio:
                best_ratio = gap_ratio
                best_split = idx

    if best_split is None:
        return (
            {"present": False, "count": None},
            {"max_target": float(vals[-1]), "median_target": median_val},
        )

    bulk = vals[: best_split + 1]
    outliers = vals[best_split + 1 :]
    scaled_outliers = outliers / factor
    bulk_min, bulk_max = float(bulk.min()), float(bulk.max())
    in_bulk_fraction = float(
        np.mean((scaled_outliers >= bulk_min * 0.8) & (scaled_outliers <= bulk_max * 1.2))
    )

    if in_bulk_fraction >= 0.8:
        threshold = float(outliers.min())
        typo_mask = df[target_col] >= threshold
        record_ids = (
            df.loc[typo_mask, "record_id"].tolist()
            if "record_id" in df.columns
            else df.index[typo_mask].tolist()
        )
        finding = {"present": True, "count": int(typo_mask.sum())}
        evidence = {
            "threshold_min_typo": threshold,
            "bulk_max": bulk_max,
            "empty_gap_kg": round(threshold - bulk_max, 2),
            "gap_ratio": round(best_ratio, 4),
            "scaled_in_bulk_fraction": round(in_bulk_fraction, 4),
            "affected_record_ids": record_ids,
            "affected_values": [float(v) for v in sorted(outliers, reverse=True)],
            "corrected_values_div_factor": [
                round(float(v / factor), 2) for v in sorted(outliers, reverse=True)
            ],
        }
        return finding, evidence

    return (
        {"present": False, "count": None},
        {"max_target": float(vals[-1]), "median_target": median_val},
    )


def detect_spelling_variants(
    train_df: pd.DataFrame,
    ref_df: pd.DataFrame,
    categorical_cols: list[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Detect categorical spelling variants using later.csv as the clean reference."""
    details: dict[str, Any] = {}
    affected_cols: list[dict[str, Any]] = []

    for col in categorical_cols:
        canonical = sorted(ref_df[col].dropna().astype(str).unique().tolist())
        raw_unique = train_df[col].dropna().astype(str).unique().tolist()
        non_canonical = [val for val in raw_unique if val not in canonical]
        affected_rows = int((~train_df[col].isin(canonical)).sum())

        col_info: dict[str, Any] = {
            "canonical_levels": canonical,
            "true_levels": len(canonical),
            "raw_unique_count": len(raw_unique),
            "non_canonical_variants": sorted(non_canonical),
            "affected_rows": affected_rows,
        }

        if non_canonical:
            col_info["mapping"] = build_spelling_map(raw_unique, canonical)
            affected_cols.append({"column": col, **col_info})

        details[col] = col_info

    if affected_cols:
        best = max(affected_cols, key=lambda c: c["affected_rows"])
        finding = {
            "present": True,
            "column": best["column"],
            "true_levels": best["true_levels"],
        }
    else:
        finding = {"present": False, "column": None, "true_levels": None}

    return finding, details


def inspect_all_issues(
    train_df: pd.DataFrame,
    later_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    params: dict[str, Any],
) -> dict[str, Any]:
    """Run all seven data-quality checks and return findings plus evidence."""
    proj = params["project"]
    feats = params["features"]
    dq = params["data_quality"]

    numeric_cols: list[str] = list(feats["numeric"])
    categorical_cols: list[str] = list(feats["categorical"])
    target_col: str = proj["target_column"]
    group_col: str = proj["group_column"]
    date_col: str = proj["date_column"]
    id_col: str = proj["id_column"]

    f_leak, e_leak = detect_leaking_column(train_df, holdout_df, target_col)
    f_unit, e_unit = detect_unit_mixup(
        train_df,
        numeric_cols=numeric_cols,
        group_col=group_col,
        candidate_factors=dq.get("unit_mixup_candidate_factors", [10, 12, 60, 100, 1000]),
    )
    f_sent, e_sent = detect_sentinel_value(train_df, numeric_cols=numeric_cols, ref_df=later_df)
    f_dups, e_dups = detect_duplicate_rows(train_df, id_col=id_col)
    f_stuck, e_stuck = detect_stuck_sensor(
        train_df,
        numeric_cols=numeric_cols,
        date_col=date_col,
        id_col=id_col,
        min_run_rows=int(dq.get("stuck_sensor_min_run_rows", 15)),
        min_run_days=int(dq.get("stuck_sensor_min_run_days", 5)),
    )
    f_typos, e_typos = detect_target_typos(
        train_df,
        target_col=target_col,
        factor=float(dq.get("target_typo_factor", 10.0)),
    )
    f_spell, e_spell = detect_spelling_variants(
        train_df,
        ref_df=later_df,
        categorical_cols=categorical_cols,
    )

    return {
        "data_issues": {
            "leaking_column": f_leak,
            "unit_mixup": f_unit,
            "sentinel_value": f_sent,
            "duplicate_rows": f_dups,
            "stuck_sensor": f_stuck,
            "target_typos": f_typos,
            "spelling_variants": f_spell,
        },
        "evidence": {
            "leaking_column": e_leak,
            "unit_mixup": e_unit,
            "sentinel_value": e_sent,
            "duplicate_rows": e_dups,
            "stuck_sensor": e_stuck,
            "target_typos": e_typos,
            "spelling_variants": e_spell,
        },
    }


def clean_training_data(
    train_df: pd.DataFrame,
    later_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    params: dict[str, Any],
    audit: dict[str, Any] | None = None,
    target_typo_strategy: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return a clean copy of train_df using only reproducible, leak-free rules."""
    if audit is None:
        audit = inspect_all_issues(train_df, later_df, holdout_df, params)

    issues = audit["data_issues"]
    evidence = audit["evidence"]
    proj = params["project"]
    dq = params["data_quality"]

    target_col = proj["target_column"]
    group_col = proj["group_column"]
    date_col = proj["date_column"]
    factor = float(dq.get("target_typo_factor", 10.0))
    strategy = target_typo_strategy or str(dq.get("target_typo_strategy", "divide"))

    df = train_df.copy()
    actions: list[str] = []

    # 1. Remove exact duplicate rows if present
    if issues["duplicate_rows"]["present"]:
        before = len(df)
        df = df.drop_duplicates().reset_index(drop=True)
        actions.append(f"Dropped {before - len(df)} exact duplicate rows.")

    # 2. Drop post-outcome leaking column if present
    if issues["leaking_column"]["present"]:
        leak_col = issues["leaking_column"]["column"]
        if leak_col in df.columns:
            df = df.drop(columns=[leak_col])
            actions.append(f"Dropped leaking column '{leak_col}'.")

    # 3. Fix unit mixup if present
    if issues["unit_mixup"]["present"]:
        u_col = issues["unit_mixup"]["column"]
        u_grp = issues["unit_mixup"]["group_value"]
        u_fac = float(issues["unit_mixup"]["factor"])
        mask = df[group_col] == u_grp
        df.loc[mask, u_col] = df.loc[mask, u_col] / u_fac
        actions.append(
            f"Corrected unit mixup in '{u_col}' for {group_col}=='{u_grp}' by dividing by {u_fac}."
        )

    # 4. Replace sentinel value with NaN if present
    if issues["sentinel_value"]["present"]:
        s_col = issues["sentinel_value"]["column"]
        s_val = issues["sentinel_value"]["value"]
        mask = df[s_col] == s_val
        df.loc[mask, s_col] = np.nan
        actions.append(f"Replaced {int(mask.sum())} sentinel values ({s_val}) in '{s_col}' with NaN.")

    # 5. Mask stuck sensor period with NaN if present
    if issues["stuck_sensor"]["present"]:
        st_col = issues["stuck_sensor"]["column"]
        st_start = issues["stuck_sensor"]["start_date"]
        st_end = issues["stuck_sensor"]["end_date"]
        mask = (df[date_col] >= st_start) & (df[date_col] <= st_end)
        df.loc[mask, st_col] = np.nan
        actions.append(
            f"Masked {int(mask.sum())} stuck-sensor values in '{st_col}' ({st_start} to {st_end}) as NaN."
        )

    # 6. Fix 10x target typos detected purely from catch_kg distribution
    if issues["target_typos"]["present"]:
        threshold = float(evidence["target_typos"]["threshold_min_typo"])
        mask = df[target_col] >= threshold
        count_fixed = int(mask.sum())
        if strategy == "divide":
            df.loc[mask, target_col] = (df.loc[mask, target_col] / factor).round(1)
            actions.append(
                f"Divided {count_fixed} 10x typo values in '{target_col}' (>= {threshold}) by {factor}."
            )
        elif strategy == "drop":
            df = df.loc[~mask].reset_index(drop=True)
            actions.append(
                f"Dropped {count_fixed} 10x typo rows in '{target_col}' (>= {threshold})."
            )
        else:
            raise ValueError(f"Unsupported target_typo_strategy: {strategy!r}")

    # 7. Canonicalize categorical spelling variants using later.csv clean levels
    if issues["spelling_variants"]["present"]:
        sp_col = issues["spelling_variants"]["column"]
        sp_info = evidence["spelling_variants"][sp_col]
        mapping = sp_info["mapping"]
        changed = int((df[sp_col] != df[sp_col].map(mapping)).sum())
        df[sp_col] = df[sp_col].map(mapping)
        actions.append(
            f"Canonicalized {changed} spelling-variant rows in '{sp_col}' into "
            f"{sp_info['true_levels']} levels ({sp_info['canonical_levels']})."
        )

    summary = {
        "rows_before": int(len(train_df)),
        "rows_after": int(len(df)),
        "cols_before": int(train_df.shape[1]),
        "cols_after": int(df.shape[1]),
        "actions": actions,
    }
    return df, summary


def validate_cleaned_dataset(
    clean_df: pd.DataFrame,
    later_df: pd.DataFrame,
    params: dict[str, Any],
    leaking_column: str | None = None,
) -> dict[str, Any]:
    """Run post-cleaning validation checks on the cleaned training dataframe."""
    proj = params["project"]
    feats = params["features"]
    target_col = proj["target_column"]

    required_cols = [proj["id_column"], proj["date_column"], *feats["numeric"], *feats["categorical"], target_col]
    missing_cols = [c for c in required_cols if c not in clean_df.columns]
    if missing_cols:
        raise ValueError(f"Cleaned dataset missing required columns: {missing_cols}")

    if leaking_column and leaking_column in clean_df.columns:
        raise ValueError(f"Leaking column '{leaking_column}' still present in cleaned dataset!")

    if int(clean_df.duplicated().sum()) != 0:
        raise ValueError("Duplicate rows remain in cleaned dataset.")

    for cat_col in feats["categorical"]:
        canonical = set(later_df[cat_col].dropna().unique())
        actual = set(clean_df[cat_col].dropna().unique())
        unexpected = actual - canonical
        if unexpected:
            raise ValueError(f"Unexpected values in '{cat_col}': {unexpected}")

    if clean_df[target_col].isna().any():
        raise ValueError(f"Missing target values in '{target_col}'.")
    if float(clean_df[target_col].max()) > 1000.0 or float(clean_df[target_col].min()) < 0.0:
        raise ValueError(
            f"Unexpected target range after cleaning: [{clean_df[target_col].min()}, {clean_df[target_col].max()}]"
        )

    return {
        "passed": True,
        "rows": int(len(clean_df)),
        "columns": list(clean_df.columns),
        "null_counts": {k: int(v) for k, v in clean_df.isna().sum().items()},
        "target_min": round(float(clean_df[target_col].min()), 2),
        "target_median": round(float(clean_df[target_col].median()), 2),
        "target_mean": round(float(clean_df[target_col].mean()), 2),
        "target_max": round(float(clean_df[target_col].max()), 2),
        "categorical_levels": {
            c: sorted(clean_df[c].unique().tolist()) for c in feats["categorical"]
        },
    }


def run_cli() -> None:
    """CLI entrypoint for inspecting data issues and producing cleaned train data."""
    parser = argparse.ArgumentParser(description="MP211 data-quality audit and cleaning")
    parser.add_argument("--params", default="params.yaml", help="Path to params.yaml")
    parser.add_argument("--clean", action="store_true", help="Write cleaned dataset to processed_train path")
    parser.add_argument(
        "--save-audit",
        action="store_true",
        help="Save full reproducible audit evidence JSON to paths.audit_report",
    )
    parser.add_argument(
        "--target-typo-strategy",
        choices=["divide", "drop"],
        default=None,
        help="Override how 10x target typos are handled (default from params.yaml)",
    )
    args = parser.parse_args()

    params = load_params(args.params)
    paths = params["paths"]

    train_path = resolve_path(paths["raw_train"])
    later_path = resolve_path(paths["raw_later"])
    holdout_path = resolve_path(paths["raw_holdout"])

    sha_before = {
        "train.csv": compute_sha256(train_path),
        "later.csv": compute_sha256(later_path),
        "holdout_features.csv": compute_sha256(holdout_path),
    }

    train_df = pd.read_csv(train_path)
    later_df = pd.read_csv(later_path)
    holdout_df = pd.read_csv(holdout_path)

    audit = inspect_all_issues(train_df, later_df, holdout_df, params)
    clean_df, clean_summary = clean_training_data(
        train_df,
        later_df,
        holdout_df,
        params,
        audit=audit,
        target_typo_strategy=args.target_typo_strategy,
    )
    validation = validate_cleaned_dataset(
        clean_df,
        later_df,
        params,
        leaking_column=audit["data_issues"]["leaking_column"]["column"],
    )

    output_path: Path | None = None
    if args.clean:
        output_path = resolve_path(paths["processed_train"])
        output_path.parent.mkdir(parents=True, exist_ok=True)
        clean_df.to_csv(output_path, index=False)

    sha_after = {
        "train.csv": compute_sha256(train_path),
        "later.csv": compute_sha256(later_path),
        "holdout_features.csv": compute_sha256(holdout_path),
    }
    assert sha_before == sha_after, "Raw CSV hash changed unexpectedly!"

    report = {
        "data_issues": audit["data_issues"],
        "cleaning_summary": clean_summary,
        "validation": validation,
        "raw_sha256_verified": sha_after,
        "cleaned_output_path": str(output_path) if output_path else None,
        "before_stats": {
            "rows": int(len(train_df)),
            "cols": int(train_df.shape[1]),
            "catch_kg_min": round(float(train_df["catch_kg"].min()), 2),
            "catch_kg_median": round(float(train_df["catch_kg"].median()), 2),
            "catch_kg_mean": round(float(train_df["catch_kg"].mean()), 2),
            "catch_kg_max": round(float(train_df["catch_kg"].max()), 2),
            "boat_unique_count": int(train_df["boat"].nunique()),
            "has_kg_sold_at_auction": "kg_sold_at_auction" in train_df.columns,
        },
        "after_stats": {
            "rows": int(len(clean_df)),
            "cols": int(clean_df.shape[1]),
            "catch_kg_min": round(float(clean_df["catch_kg"].min()), 2),
            "catch_kg_median": round(float(clean_df["catch_kg"].median()), 2),
            "catch_kg_mean": round(float(clean_df["catch_kg"].mean()), 2),
            "catch_kg_max": round(float(clean_df["catch_kg"].max()), 2),
            "boat_unique_count": int(clean_df["boat"].nunique()),
            "has_kg_sold_at_auction": "kg_sold_at_auction" in clean_df.columns,
        },
        "evidence_highlights": {
            "leaking_column": audit["evidence"]["leaking_column"],
            "unit_mixup_max_min_ratios": audit["evidence"]["unit_mixup"]["max_to_min_group_mean_ratio"],
            "sentinel_value_candidates": audit["evidence"]["sentinel_value"]["candidates"],
            "duplicate_rows": audit["evidence"]["duplicate_rows"],
            "stuck_sensor_longest_runs": audit["evidence"]["stuck_sensor"]["longest_consecutive_run_per_column"],
            "target_typos": audit["evidence"]["target_typos"],
            "spelling_variants": {
                k: {
                    "true_levels": v["true_levels"],
                    "raw_unique_count": v["raw_unique_count"],
                    "affected_rows": v["affected_rows"],
                    "non_canonical_variants": v["non_canonical_variants"],
                }
                for k, v in audit["evidence"]["spelling_variants"].items()
            },
        },
    }
    if args.save_audit:
        audit_out = resolve_path(paths.get("audit_report", "reports/data_audit.json"))
        audit_out.parent.mkdir(parents=True, exist_ok=True)
        audit_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    run_cli()
