import numpy as np
import pandas as pd
import pytest

from photsat.null_thresholds import (
    apply_null_thresholds,
    estimate_depth_threshold_with_null_detection,
    make_null_trial_grid,
    run_position_null_bls_grid,
    summarize_detection_with_null_thresholds,
    summarize_null_bls_thresholds,
    summarize_position_level_detection_with_null_thresholds,
)


def _representative_positions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "sky_position_id": ["pos_a", "pos_b"],
            "ra_deg": [10.0, 20.0],
            "dec_deg": [0.0, 10.0],
            "representative_reason": ["reference", "high coverage"],
        }
    )


def _manual_window() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                [
                    "2028-01-01",
                    "2028-01-02",
                    "2028-01-03",
                    "2028-01-04",
                    "2028-01-05",
                    "2028-01-06",
                    "2028-01-07",
                    "2028-01-08",
                    "2028-01-09",
                    "2028-01-10",
                ]
            ),
            "photsat_band": [
                "WIDE",
                "RED",
                "WIDE",
                "RED",
                "WIDE",
                "RED",
                "WIDE",
                "RED",
                "WIDE",
                "RED",
            ],
            "angular_separation_deg": np.ones(10),
            "fov_x_deg": np.linspace(-1.0, 1.0, 10),
            "fov_y_deg": np.linspace(1.0, -1.0, 10),
        }
    )


def test_make_null_trial_grid_row_count_and_columns():
    grid = make_null_trial_grid(
        magnitude_values=[10.0, 12.0],
        color_bins=["solar"],
        random_seeds=[1, 2, 3],
    )

    required_columns = {
        "trial_id",
        "gaia_g_mag",
        "color_bin",
        "period_days",
        "duration_days",
        "depth_flux",
        "epoch_days",
        "random_seed",
    }
    assert len(grid) == 6
    assert required_columns.issubset(grid.columns)
    assert (grid["depth_flux"] == 0.0).all()
    assert grid["trial_id"].is_unique
    assert set(grid["random_seed"]) == {1, 2, 3}


def test_make_null_trial_grid_validation():
    with pytest.raises(ValueError, match="shorter"):
        make_null_trial_grid([10.0], ["solar"], [1], period_days=1.0, duration_days=1.0)

    with pytest.raises(ValueError, match="period_days"):
        make_null_trial_grid([10.0], ["solar"], [1], period_days=0.0)

    with pytest.raises(ValueError, match="random_seeds"):
        make_null_trial_grid([10.0], ["solar"], [])


def test_run_position_null_bls_grid_handles_normal_windows():
    null_grid = make_null_trial_grid([8.0], ["solar"], [1])
    windows = {"pos_a": _manual_window(), "pos_b": _manual_window()}

    results = run_position_null_bls_grid(
        observation_windows=windows,
        representative_positions=_representative_positions(),
        null_trial_grid=null_grid,
        periods=np.linspace(2.0, 8.0, 30),
        durations=[0.25, 0.5],
    )

    assert len(results) == 2
    assert set(results["trial_status"]) == {"ok"}
    assert (results["depth_flux"] == 0.0).all()
    assert results["is_null_trial"].all()
    ok = results.loc[results["trial_status"] == "ok"]
    assert np.allclose(ok["expected_event_snr"], 0.0)


def test_run_position_null_bls_grid_handles_empty_window():
    null_grid = make_null_trial_grid([8.0], ["solar"], [1])
    positions = _representative_positions().iloc[[0]].copy()

    results = run_position_null_bls_grid(
        observation_windows={"pos_a": pd.DataFrame()},
        representative_positions=positions,
        null_trial_grid=null_grid,
        periods=np.linspace(2.0, 8.0, 30),
        durations=[0.25, 0.5],
    )

    row = results.iloc[0]
    assert row["trial_status"] == "skipped_no_observations"
    assert row["n_observations"] == 0
    assert bool(row["is_null_trial"])


def test_run_position_null_bls_grid_handles_missing_window():
    null_grid = make_null_trial_grid([8.0], ["solar"], [1])
    positions = _representative_positions().iloc[[0]].copy()

    results = run_position_null_bls_grid(
        observation_windows={},
        representative_positions=positions,
        null_trial_grid=null_grid,
        periods=np.linspace(2.0, 8.0, 30),
        durations=[0.25, 0.5],
    )

    row = results.iloc[0]
    assert row["trial_status"] == "error"
    assert "missing observation window" in row["error_message"]


def test_invalid_band_window_records_error():
    null_grid = make_null_trial_grid([8.0], ["solar"], [1])
    positions = _representative_positions().iloc[[0]].copy()
    window = _manual_window()
    window.loc[0, "photsat_band"] = "BOUNDARY"

    results = run_position_null_bls_grid(
        observation_windows={"pos_a": window},
        representative_positions=positions,
        null_trial_grid=null_grid,
        periods=np.linspace(2.0, 8.0, 30),
        durations=[0.25, 0.5],
    )

    row = results.iloc[0]
    assert row["trial_status"] == "error"
    assert "WIDE/RED" in row["error_message"] or "invalid" in row["error_message"]


def test_summarize_null_bls_thresholds_computes_quantiles():
    null_results = pd.DataFrame(
        {
            "sky_position_id": ["pos_a"] * 3,
            "ra_deg": [10.0] * 3,
            "dec_deg": [0.0] * 3,
            "gaia_g_mag": [10.0] * 3,
            "color_bin": ["solar"] * 3,
            "trial_status": ["ok", "ok", "ok"],
            "best_power_sde": [1.0, 2.0, 3.0],
            "best_depth_snr": [4.0, 5.0, 6.0],
            "best_power": [0.1, 0.2, 0.3],
        }
    )

    summary = summarize_null_bls_thresholds(null_results, quantile_levels=[0.5, 1.0])
    row = summary.iloc[0]

    assert row["best_power_sde_q50"] == pytest.approx(2.0)
    assert row["best_power_sde_q100"] == pytest.approx(3.0)
    assert row["best_depth_snr_q50"] == pytest.approx(5.0)
    assert row["best_power_q100"] == pytest.approx(0.3)
    assert row["n_successful_null_trials"] == 3


def test_summarize_null_bls_thresholds_ignores_error_and_skipped_rows():
    null_results = pd.DataFrame(
        {
            "sky_position_id": ["pos_a"] * 5,
            "ra_deg": [10.0] * 5,
            "dec_deg": [0.0] * 5,
            "gaia_g_mag": [10.0] * 5,
            "color_bin": ["solar"] * 5,
            "trial_status": ["ok", "ok", "ok", "error", "skipped_no_observations"],
            "best_power_sde": [1.0, 2.0, 3.0, 100.0, 200.0],
            "best_depth_snr": [4.0, 5.0, 6.0, 100.0, 200.0],
            "best_power": [0.1, 0.2, 0.3, 10.0, 20.0],
        }
    )

    summary = summarize_null_bls_thresholds(null_results, quantile_levels=[1.0])
    row = summary.iloc[0]

    assert row["best_power_sde_q100"] == pytest.approx(3.0)
    assert row["n_successful_null_trials"] == 3
    assert row["n_error_null_trials"] == 1
    assert row["n_skipped_null_trials"] == 1


def test_summarize_null_bls_thresholds_rejects_invalid_quantile():
    null_results = pd.DataFrame(
        {
            "sky_position_id": ["pos_a"],
            "ra_deg": [10.0],
            "dec_deg": [0.0],
            "gaia_g_mag": [10.0],
            "color_bin": ["solar"],
            "trial_status": ["ok"],
            "best_power_sde": [1.0],
            "best_depth_snr": [1.0],
            "best_power": [1.0],
        }
    )

    with pytest.raises(ValueError, match="quantile"):
        summarize_null_bls_thresholds(null_results, quantile_levels=[-0.1])

    with pytest.raises(ValueError, match="quantile"):
        summarize_null_bls_thresholds(null_results, quantile_levels=[1.1])


def test_apply_null_thresholds_flags_detections_correctly():
    recovery_results = pd.DataFrame(
        {
            "sky_position_id": ["pos_a"] * 4,
            "ra_deg": [10.0] * 4,
            "dec_deg": [0.0] * 4,
            "gaia_g_mag": [10.0] * 4,
            "color_bin": ["solar"] * 4,
            "best_power_sde": [5.0, 2.0, 5.0, 5.0],
            "best_depth_snr": [5.0, 5.0, 2.0, 5.0],
            "period_recovered_within_tolerance": [True, True, True, False],
            "trial_status": ["ok", "ok", "ok", "error"],
        }
    )
    null_thresholds = pd.DataFrame(
        {
            "sky_position_id": ["pos_a"],
            "ra_deg": [10.0],
            "dec_deg": [0.0],
            "gaia_g_mag": [10.0],
            "color_bin": ["solar"],
            "best_power_sde_q99": [4.0],
            "best_depth_snr_q99": [4.0],
        }
    )

    result = apply_null_thresholds(recovery_results, null_thresholds)

    assert result["passes_null_sde_threshold"].tolist() == [
        True,
        False,
        True,
        True,
    ]
    assert result["passes_null_depth_snr_threshold"].tolist() == [
        True,
        True,
        False,
        True,
    ]
    assert result["passes_null_thresholds"].tolist() == [True, False, False, True]
    assert result["detected_with_null_threshold"].tolist() == [
        True,
        False,
        False,
        False,
    ]


def test_apply_null_thresholds_handles_missing_threshold_group():
    recovery_results = pd.DataFrame(
        {
            "sky_position_id": ["pos_missing"],
            "ra_deg": [20.0],
            "dec_deg": [0.0],
            "gaia_g_mag": [10.0],
            "color_bin": ["solar"],
            "best_power_sde": [5.0],
            "best_depth_snr": [5.0],
            "period_recovered_within_tolerance": [True],
            "trial_status": ["ok"],
        }
    )
    null_thresholds = pd.DataFrame(
        {
            "sky_position_id": ["pos_a"],
            "ra_deg": [10.0],
            "dec_deg": [0.0],
            "gaia_g_mag": [10.0],
            "color_bin": ["solar"],
            "best_power_sde_q99": [4.0],
            "best_depth_snr_q99": [4.0],
        }
    )

    result = apply_null_thresholds(recovery_results, null_thresholds)
    row = result.iloc[0]

    assert np.isnan(row["null_best_power_sde_threshold"])
    assert np.isnan(row["null_best_depth_snr_threshold"])
    assert not bool(row["passes_null_thresholds"])
    assert not bool(row["detected_with_null_threshold"])


def test_summarize_detection_with_null_thresholds_computes_fractions():
    thresholded_results = pd.DataFrame(
        {
            "position_trial_id": [0, 1, 2, 3],
            "sky_position_id": ["pos_a"] * 4,
            "ra_deg": [10.0] * 4,
            "dec_deg": [0.0] * 4,
            "gaia_g_mag": [10.0] * 4,
            "color_bin": ["solar"] * 4,
            "period_days": [5.0] * 4,
            "duration_days": [0.5] * 4,
            "depth_flux": [0.1] * 4,
            "trial_status": ["ok", "ok", "error", "skipped_no_observations"],
            "period_recovered_within_tolerance": [True, False, True, True],
            "passes_null_thresholds": [True, True, True, True],
            "detected_with_null_threshold": [True, False, False, False],
            "expected_event_snr": [5.0, 4.0, np.nan, np.nan],
            "best_power_sde": [8.0, 7.0, np.nan, np.nan],
            "best_depth_snr": [6.0, 5.0, np.nan, np.nan],
        }
    )

    summary = summarize_detection_with_null_thresholds(thresholded_results)
    row = summary.iloc[0]

    assert row["n_trials"] == 4
    assert row["n_successful_trials"] == 2
    assert row["n_period_recovered"] == 1
    assert row["n_passing_null_thresholds"] == 2
    assert row["n_detected_with_null_threshold"] == 1
    assert row["detection_fraction_with_null_threshold"] == pytest.approx(0.25)


def test_position_level_detection_summary_merges_window_summary():
    thresholded_results = pd.DataFrame(
        {
            "position_trial_id": [0, 1, 2],
            "sky_position_id": ["pos_a", "pos_a", "pos_b"],
            "ra_deg": [10.0, 10.0, 20.0],
            "dec_deg": [0.0, 0.0, 10.0],
            "trial_status": ["ok", "ok", "ok"],
            "period_recovered_within_tolerance": [True, False, True],
            "passes_null_thresholds": [True, True, False],
            "detected_with_null_threshold": [True, False, False],
        }
    )
    window_summary = pd.DataFrame(
        {
            "sky_position_id": ["pos_a", "pos_b"],
            "n_observations": [100, 50],
            "n_wide_observations": [60, 20],
            "n_red_observations": [40, 30],
            "wide_fraction": [0.6, 0.4],
            "red_fraction": [0.4, 0.6],
            "max_gap_days": [5.0, 10.0],
        }
    )

    summary = summarize_position_level_detection_with_null_thresholds(
        thresholded_results,
        window_summary=window_summary,
    )

    assert len(summary) == 2
    assert "n_observations_window" in summary.columns
    assert "wide_fraction" in summary.columns
    assert "n_observations" not in summary.columns
    assert (
        summary.loc[summary["sky_position_id"] == "pos_a"].iloc[0][
            "n_observations_window"
        ]
        == 100
    )


def test_estimate_depth_threshold_with_null_detection():
    detection_summary = pd.DataFrame(
        {
            "sky_position_id": ["pos_a", "pos_a", "pos_a"],
            "ra_deg": [10.0, 10.0, 10.0],
            "dec_deg": [0.0, 0.0, 0.0],
            "gaia_g_mag": [10.0, 10.0, 10.0],
            "color_bin": ["solar", "solar", "solar"],
            "period_days": [5.0, 5.0, 5.0],
            "duration_days": [0.5, 0.5, 0.5],
            "depth_flux": [0.003, 0.01, 0.03],
            "detection_fraction_with_null_threshold": [0.0, 0.5, 1.0],
        }
    )

    depth50 = estimate_depth_threshold_with_null_detection(detection_summary, 0.5)
    depth90 = estimate_depth_threshold_with_null_detection(detection_summary, 0.9)

    assert depth50.loc[0, "depth_flux_threshold"] == pytest.approx(0.01)
    assert depth50.loc[0, "detection_fraction_at_threshold"] == pytest.approx(0.5)
    assert depth90.loc[0, "depth_flux_threshold"] == pytest.approx(0.03)

    not_reached_input = detection_summary.copy()
    not_reached_input["detection_fraction_with_null_threshold"] = [0.0, 0.2, 0.4]
    not_reached = estimate_depth_threshold_with_null_detection(
        not_reached_input,
        0.9,
    )
    assert np.isnan(not_reached.loc[0, "depth_flux_threshold"])
    assert not_reached.loc[0, "threshold_status"] == "not_reached"
