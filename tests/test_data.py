"""Synthetic-data unit tests for Phase 3 data-quality detection and cleaning."""

from __future__ import annotations

import numpy as np
import pandas as pd

from mp211.data import (
    clean_training_data,
    detect_duplicate_rows,
    detect_sentinel_value,
    detect_stuck_sensor,
    detect_unit_mixup,
    inspect_all_issues,
    validate_cleaned_dataset,
)
from mp211.utils import load_params


def _make_clean_synthetic_dfs(n: int = 120, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create small synthetic train, later, and holdout DataFrames without reading CSVs."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2026-01-01", periods=n, freq="D").strftime("%Y-%m-%d")
    boats = rng.choice(["country_boat", "motorised", "trawler"], size=n)
    harbours = rng.choice(["North Jetty", "South Jetty", "Lagoon"], size=n)

    trip_hours = np.round(rng.uniform(3.0, 20.0, size=n), 1)
    distance = np.round(rng.uniform(2.0, 60.0, size=n), 1)
    crew = rng.integers(2, 13, size=n)
    wave = np.round(rng.uniform(0.2, 3.0, size=n), 2)
    temp = np.round(rng.uniform(22.0, 32.0, size=n), 1)
    net_len = rng.integers(100, 1500, size=n)

    catch = np.round(
        220.0 + 10.0 * trip_hours + 1.2 * distance - 55.0 * wave + 0.08 * net_len + rng.normal(0, 8, size=n),
        1,
    )
    catch = np.clip(catch, 80.0, 650.0)

    train_df = pd.DataFrame(
        {
            "record_id": [f"R{i:05d}" for i in range(1, n + 1)],
            "date": dates,
            "trip_hours": trip_hours,
            "distance_from_shore_km": distance,
            "crew": crew,
            "wave_height_m": wave,
            "water_temp_c": temp,
            "net_length_m": net_len,
            "boat": boats,
            "harbour": harbours,
            "catch_kg": catch,
        }
    )

    later_df = train_df.iloc[:40].copy().reset_index(drop=True)
    holdout_df = train_df.drop(columns=["catch_kg"]).iloc[:25].copy().reset_index(drop=True)
    return train_df, later_df, holdout_df


def test_clean_synthetic_dataset_has_no_false_positives() -> None:
    params = load_params()
    train_df, later_df, holdout_df = _make_clean_synthetic_dfs()

    audit = inspect_all_issues(train_df, later_df, holdout_df, params)
    for issue_name, result in audit["data_issues"].items():
        assert result["present"] is False, f"False positive triggered for {issue_name}: {result}"


def test_detect_and_clean_leaking_typos_and_spelling_variants() -> None:
    params = load_params()
    train_df, later_df, holdout_df = _make_clean_synthetic_dfs(n=150, seed=7)

    # Inject leaking column missing from holdout
    train_df["kg_sold_at_auction"] = np.round(train_df["catch_kg"] * 0.99, 1)

    # Inject 3 exact 10x target typos
    typo_indices = [5, 42, 99]
    original_targets = train_df.loc[typo_indices, "catch_kg"].to_numpy().copy()
    train_df.loc[typo_indices, "catch_kg"] = np.round(original_targets * 10.0, 1)

    # Inject boat spelling variants
    train_df.loc[0, "boat"] = "mot."
    train_df.loc[1, "boat"] = "TRAWLER"
    train_df.loc[2, "boat"] = "country boat"
    train_df.loc[3, "boat"] = " motorised "

    audit = inspect_all_issues(train_df, later_df, holdout_df, params)
    issues = audit["data_issues"]

    assert issues["leaking_column"] == {"present": True, "column": "kg_sold_at_auction"}
    assert issues["target_typos"] == {"present": True, "count": 3}
    assert issues["spelling_variants"] == {"present": True, "column": "boat", "true_levels": 3}
    assert issues["unit_mixup"]["present"] is False
    assert issues["sentinel_value"]["present"] is False
    assert issues["duplicate_rows"]["present"] is False
    assert issues["stuck_sensor"]["present"] is False

    clean_df, _ = clean_training_data(train_df, later_df, holdout_df, params, audit=audit)
    validation = validate_cleaned_dataset(
        clean_df,
        later_df,
        params,
        leaking_column="kg_sold_at_auction",
    )

    assert validation["passed"] is True
    assert len(clean_df) == len(train_df)
    assert "kg_sold_at_auction" not in clean_df.columns
    assert set(clean_df["boat"].unique()) == {"country_boat", "motorised", "trawler"}
    np.testing.assert_allclose(
        clean_df.loc[typo_indices, "catch_kg"].to_numpy(),
        original_targets,
        atol=0.11,
    )


def test_detect_other_four_handbook_defects_on_synthetic_injections() -> None:
    params = load_params()
    train_df, later_df, _ = _make_clean_synthetic_dfs(n=120, seed=19)
    num_cols = list(params["features"]["numeric"])

    # 1. Unit mixup (distance recorded in metres for Lagoon -> 1000x)
    df_unit = train_df.copy()
    df_unit.loc[df_unit["harbour"] == "Lagoon", "distance_from_shore_km"] *= 1000.0
    f_unit, _ = detect_unit_mixup(df_unit, num_cols, group_col="harbour")
    assert f_unit == {
        "present": True,
        "column": "distance_from_shore_km",
        "group_value": "Lagoon",
        "factor": 1000,
    }

    # 2. Sentinel value (-999 repeated 8 times in water_temp_c)
    df_sent = train_df.copy()
    df_sent.loc[:7, "water_temp_c"] = -999.0
    f_sent, _ = detect_sentinel_value(df_sent, num_cols, ref_df=later_df)
    assert f_sent == {
        "present": True,
        "column": "water_temp_c",
        "value": -999,
        "count": 8,
    }

    # 3. Duplicate rows (4 extra copies)
    df_dup = pd.concat([train_df, train_df.iloc[:4]], ignore_index=True)
    f_dup, _ = detect_duplicate_rows(df_dup, id_col="record_id")
    assert f_dup == {"present": True, "count": 4}

    # 4. Stuck sensor (20 consecutive days on wave_height_m)
    df_stuck = train_df.copy()
    df_stuck.loc[20:39, "wave_height_m"] = 1.77
    f_stuck, _ = detect_stuck_sensor(
        df_stuck,
        num_cols,
        date_col="date",
        id_col="record_id",
        min_run_rows=15,
        min_run_days=5,
    )
    assert f_stuck["present"] is True
    assert f_stuck["column"] == "wave_height_m"
    assert f_stuck["start_date"] == str(df_stuck.loc[20, "date"])
    assert f_stuck["end_date"] == str(df_stuck.loc[39, "date"])
