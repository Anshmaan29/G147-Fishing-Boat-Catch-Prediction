"""Synthetic-data pytest suite for Phase 10 drift monitoring and v2 retraining."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mp211.monitoring import (
    chronological_split,
    compute_numeric_psi,
    compute_psi,
    decide_promotion,
    evaluate_mae_by_group,
)


def test_compute_psi_exact_ten_bins_and_identical_distribution() -> None:
    rng = np.random.default_rng(42)
    ref = rng.uniform(0.0, 10.0, size=500)

    res = compute_psi(ref, ref, bins=10, epsilon=1e-6)
    assert res["bins"] == 10
    assert len(res["expected_counts"]) == 10
    assert len(res["actual_counts"]) == 10
    assert sum(res["expected_counts"]) == 500
    assert sum(res["actual_counts"]) == 500
    assert res["psi"] == pytest.approx(0.0, abs=1e-9)


def test_compute_psi_handles_zero_frequency_bins_safely() -> None:
    expected = np.linspace(0.2, 3.0, 400)
    # Entire actual distribution sits above the median of expected -> multiple zero-count bins
    actual = np.linspace(2.2, 4.5, 200)

    res = compute_psi(expected, actual, bins=10, epsilon=1e-6)
    assert res["bins"] == 10
    assert res["zero_actual_bins"] >= 5
    assert np.isfinite(res["psi"])
    assert res["psi"] > 1.0
    assert sum(res["actual_counts"]) == 200


def test_compute_psi_fallback_preserves_ten_bins_on_tied_quantiles() -> None:
    expected = np.array([1.0] * 120 + [2.0] * 40 + [3.0] * 40)
    actual = np.array([1.0] * 60 + [2.0] * 60 + [3.0] * 80)

    res = compute_psi(expected, actual, bins=10, epsilon=1e-6)
    assert res["bins"] == 10
    assert res["binning_strategy"] == "equal_width_fallback"
    assert np.isfinite(res["psi"])
    assert res["psi"] > 0.0


def test_compute_numeric_psi_rejects_target_and_identifies_most_drifted() -> None:
    rng = np.random.default_rng(11)
    ref_df = pd.DataFrame(
        {
            "trip_hours": rng.uniform(3.0, 20.0, size=300),
            "wave_height_m": rng.uniform(0.2, 3.0, size=300),
            "catch_kg": rng.uniform(100.0, 500.0, size=300),
        }
    )
    comp_df = pd.DataFrame(
        {
            "trip_hours": rng.uniform(3.0, 20.0, size=150),
            "wave_height_m": rng.uniform(1.8, 4.2, size=150),
            "catch_kg": rng.uniform(100.0, 500.0, size=150),
        }
    )

    with pytest.raises(ValueError, match="Target column"):
        compute_numeric_psi(ref_df, comp_df, numeric_cols=["trip_hours", "catch_kg"], target_col="catch_kg")

    with pytest.raises(ValueError, match="Leaking column"):
        compute_numeric_psi(ref_df, comp_df, numeric_cols=["trip_hours", "kg_sold_at_auction"])

    result = compute_numeric_psi(
        ref_df,
        comp_df,
        numeric_cols=["trip_hours", "wave_height_m"],
        target_col="catch_kg",
        bins=10,
    )
    assert result["bins"] == 10
    assert result["most_drifted_feature"] == "wave_height_m"
    assert result["psi"]["wave_height_m"] > result["psi"]["trip_hours"]


def test_evaluate_mae_by_group_handles_expected_missing_and_unexpected_harbours() -> None:
    df = pd.DataFrame(
        {
            "harbour": [
                "North Jetty",
                "North Jetty",
                "Lagoon",
                "Lagoon",
                "Unknown Port",
                None,
            ]
        }
    )
    y_true = np.array([100.0, 200.0, 300.0, 400.0, 250.0, 150.0])
    y_pred = np.array([110.0, 190.0, 240.0, 340.0, 230.0, 140.0])

    res = evaluate_mae_by_group(
        df=df,
        y_true=y_true,
        y_pred=y_pred,
        group_col="harbour",
        expected_groups=["North Jetty", "South Jetty", "Lagoon"],
    )

    # Errors: [10, 10, 60, 60, 20, 10] -> mean = 170 / 6 = 28.3333
    assert res["overall_mae"] == pytest.approx(28.3333, abs=1e-4)
    assert res["mae_by_group"]["North Jetty"] == pytest.approx(10.0)
    assert res["mae_by_group"]["Lagoon"] == pytest.approx(60.0)
    assert res["mae_by_group"]["South Jetty"] is None
    assert res["counts_by_group"]["South Jetty"] == 0
    assert res["worst_served_group"] == "Lagoon"
    assert res["missing_group_rows"] == 1
    assert "Unknown Port" in res["unexpected_groups"]
    assert res["unexpected_groups"]["Unknown Port"]["mae"] == pytest.approx(20.0)


def test_chronological_split_70_30_sorts_dates_and_prevents_eval_leakage() -> None:
    n = 100
    dates = pd.date_range("2026-07-01", periods=n, freq="D").strftime("%Y-%m-%d")
    ordered_df = pd.DataFrame(
        {
            "record_id": [f"L{i:04d}" for i in range(1, n + 1)],
            "date": dates,
            "catch_kg": np.linspace(150.0, 450.0, n),
        }
    )
    # Deliberately shuffle rows before calling chronological_split
    shuffled = ordered_df.sample(frac=1.0, random_state=99).reset_index(drop=True)

    train_70, eval_30, meta = chronological_split(
        shuffled,
        date_col="date",
        train_fraction=0.7,
        id_col="record_id",
    )

    assert len(train_70) == 70
    assert len(eval_30) == 30
    assert meta["train_rows"] == 70 and meta["eval_rows"] == 30
    assert train_70["date"].is_monotonic_increasing
    assert eval_30["date"].is_monotonic_increasing
    assert train_70["date"].max() < eval_30["date"].min()
    assert set(train_70["record_id"]).isdisjoint(set(eval_30["record_id"]))


def test_promotion_gate_promote_boundary_and_keep_decisions() -> None:
    # Clear improvement (> 5% reduction) -> promote
    promoted = decide_promotion(mae_v1=53.7256, mae_v2=49.5223, improvement_ratio=0.95)
    assert promoted["promoted"] is True
    assert promoted["decision"] == "promote"
    assert promoted["relative_reduction_pct"] > 5.0

    # Exact 5% reduction boundary (v2 == 0.95 * v1) -> promote
    boundary = decide_promotion(mae_v1=100.0, mae_v2=95.0, improvement_ratio=0.95)
    assert boundary["promoted"] is True
    assert boundary["decision"] == "promote"

    # Below 5% improvement (4% reduction) -> keep v1
    kept_small = decide_promotion(mae_v1=100.0, mae_v2=96.0, improvement_ratio=0.95)
    assert kept_small["promoted"] is False
    assert kept_small["decision"] == "keep"

    # Worse MAE than v1 -> keep v1
    kept_worse = decide_promotion(mae_v1=50.0, mae_v2=55.0, improvement_ratio=0.95)
    assert kept_worse["promoted"] is False
    assert kept_worse["decision"] == "keep"
