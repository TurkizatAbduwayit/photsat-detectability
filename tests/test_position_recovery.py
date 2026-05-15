import numpy as np
import pandas as pd
import pytest

from photsat.position_recovery import (
    build_position_trial_grid,
    estimate_position_depth_threshold,
    run_position_injection_recovery_grid,
    summarize_position_level_recovery,
    summarize_position_recovery_grid,
)


def _representative_positions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "sky_position_id": ["pos_a", "pos_b"],
            "ra_deg": [10.0, 20.0],
            "dec_deg": [0.0, 10.0],
            "representative_reason": ["reference", "high coverage"],
            "n_observations": [5, 5],
            "wide_fraction": [0.6, 0.4],
            "red_fraction": [0.4, 0.6],
            "max_gap_days": [2.0, 3.0],
        }
    )


def _trial_grid() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "trial_id": [0, 1, 2],
            "gaia_g_mag": [8.0, 8.0, 8.0],
            "color_bin": ["solar", "solar", "solar"],
            "period_days": [5.0, 6.0, 7.0],
            "duration_days": [0.5, 0.5, 0.5],
            "depth_flux": [0.1, 0.1, 0.1],
            "epoch_days": [0.0, 0.0, 0.0],
            "random_seed": [1, 1, 1],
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


def test_build_position_trial_grid_row_count_and_columns():
    position_trial_grid = build_position_trial_grid(
        representative_positions=_representative_positions(),
        trial_grid=_trial_grid(),
    )

    assert len(position_trial_grid) == 6
    assert position_trial_grid["position_trial_id"].is_unique
    assert position_trial_grid["trial_id"].is_unique
    assert set(position_trial_grid["base_trial_id"]) == {0, 1, 2}
    assert set(position_trial_grid["sky_position_id"]) == {"pos_a", "pos_b"}
    assert "representative_reason" in position_trial_grid.columns


def test_build_position_trial_grid_rejects_missing_columns():
    positions = _representative_positions().drop(columns=["sky_position_id"])
    with pytest.raises(ValueError, match="sky_position_id"):
        build_position_trial_grid(positions, _trial_grid())

    with pytest.raises(ValueError, match="period_days"):
        build_position_trial_grid(
            _representative_positions(),
            _trial_grid().drop(columns=["period_days"]),
        )

    with pytest.raises(ValueError, match="depth_flux"):
        build_position_trial_grid(
            _representative_positions(),
            _trial_grid().drop(columns=["depth_flux"]),
        )


def test_run_position_injection_recovery_grid_handles_normal_windows():
    positions = _representative_positions()
    trial_grid = pd.DataFrame(
        {
            "trial_id": [0],
            "gaia_g_mag": [8.0],
            "color_bin": ["solar"],
            "period_days": [5.0],
            "duration_days": [0.5],
            "depth_flux": [0.1],
            "epoch_days": [0.0],
            "random_seed": [1],
        }
    )
    position_trial_grid = build_position_trial_grid(positions, trial_grid)
    windows = {"pos_a": _manual_window(), "pos_b": _manual_window()}

    results = run_position_injection_recovery_grid(
        observation_windows=windows,
        position_trial_grid=position_trial_grid,
        periods=np.linspace(2.0, 8.0, 40),
        durations=[0.25, 0.5],
    )

    assert len(results) == len(position_trial_grid)
    assert "trial_status" in results.columns
    assert set(results["trial_status"]) == {"ok"}
    assert set(results["sky_position_id"]) == {"pos_a", "pos_b"}
    assert (results["n_observations"] > 0).all()


def test_run_position_injection_recovery_grid_handles_empty_window():
    positions = _representative_positions().iloc[[0]].copy()
    position_trial_grid = build_position_trial_grid(positions, _trial_grid().iloc[[0]])

    results = run_position_injection_recovery_grid(
        observation_windows={"pos_a": pd.DataFrame()},
        position_trial_grid=position_trial_grid,
        periods=np.linspace(2.0, 8.0, 40),
        durations=[0.25, 0.5],
    )

    row = results.iloc[0]
    assert row["trial_status"] == "skipped_no_observations"
    assert row["n_observations"] == 0
    assert not bool(row["period_recovered_within_tolerance"])


def test_run_position_injection_recovery_grid_handles_missing_window():
    positions = _representative_positions().iloc[[0]].copy()
    position_trial_grid = build_position_trial_grid(positions, _trial_grid().iloc[[0]])

    results = run_position_injection_recovery_grid(
        observation_windows={},
        position_trial_grid=position_trial_grid,
        periods=np.linspace(2.0, 8.0, 40),
        durations=[0.25, 0.5],
    )

    row = results.iloc[0]
    assert row["trial_status"] == "error"
    assert "missing observation window" in row["error_message"]


def test_invalid_band_window_records_error():
    positions = _representative_positions().iloc[[0]].copy()
    position_trial_grid = build_position_trial_grid(positions, _trial_grid().iloc[[0]])
    bad_window = _manual_window()
    bad_window.loc[0, "photsat_band"] = "BOUNDARY"

    results = run_position_injection_recovery_grid(
        observation_windows={"pos_a": bad_window},
        position_trial_grid=position_trial_grid,
        periods=np.linspace(2.0, 8.0, 40),
        durations=[0.25, 0.5],
    )

    row = results.iloc[0]
    assert row["trial_status"] == "error"
    assert "WIDE/RED" in row["error_message"] or "invalid" in row["error_message"]


def test_summarize_position_recovery_grid_computes_counts():
    position_results = pd.DataFrame(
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
            "trial_status": [
                "ok",
                "ok",
                "error",
                "skipped_no_observations",
            ],
            "period_recovered_within_tolerance": [True, False, True, True],
            "expected_event_snr": [5.0, 4.0, np.nan, np.nan],
            "n_in_event_points": [2, 1, 0, 0],
        }
    )

    summary = summarize_position_recovery_grid(position_results)
    row = summary.iloc[0]

    assert row["n_trials"] == 4
    assert row["n_successful_trials"] == 2
    assert row["n_error_trials"] == 1
    assert row["n_skipped_trials"] == 1
    assert row["n_recovered"] == 1
    assert row["recovery_fraction"] == pytest.approx(0.25)


def test_summarize_position_level_recovery_merges_window_columns():
    position_results = pd.DataFrame(
        {
            "position_trial_id": [0, 1, 2],
            "sky_position_id": ["pos_a", "pos_a", "pos_b"],
            "ra_deg": [10.0, 10.0, 20.0],
            "dec_deg": [0.0, 0.0, 10.0],
            "trial_status": ["ok", "ok", "error"],
            "period_recovered_within_tolerance": [True, False, False],
            "expected_event_snr": [5.0, 4.0, np.nan],
            "n_in_event_points": [2, 1, 0],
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
            "representative_reason": ["reference", "low coverage"],
        }
    )

    summary = summarize_position_level_recovery(position_results, window_summary)

    assert len(summary) == 2
    assert "overall_recovery_fraction" in summary.columns
    assert "n_observations_window" in summary.columns
    assert "n_observations" not in summary.columns
    pos_a = summary.loc[summary["sky_position_id"] == "pos_a"].iloc[0]
    assert pos_a["n_observations_window"] == 100
    assert pos_a["wide_fraction"] == pytest.approx(0.6)


def test_estimate_position_depth_threshold():
    recovery_summary = pd.DataFrame(
        {
            "sky_position_id": ["pos_a", "pos_a", "pos_a"],
            "ra_deg": [10.0, 10.0, 10.0],
            "dec_deg": [0.0, 0.0, 0.0],
            "gaia_g_mag": [10.0, 10.0, 10.0],
            "color_bin": ["solar", "solar", "solar"],
            "period_days": [5.0, 5.0, 5.0],
            "duration_days": [0.5, 0.5, 0.5],
            "depth_flux": [0.003, 0.01, 0.03],
            "recovery_fraction": [0.0, 0.5, 1.0],
        }
    )

    depth50 = estimate_position_depth_threshold(recovery_summary, 0.5)
    depth90 = estimate_position_depth_threshold(recovery_summary, 0.9)
    depth101 = estimate_position_depth_threshold(recovery_summary, 1.0)

    assert depth50.loc[0, "depth_flux_threshold"] == pytest.approx(0.01)
    assert depth90.loc[0, "depth_flux_threshold"] == pytest.approx(0.03)
    assert depth101.loc[0, "depth_flux_threshold"] == pytest.approx(0.03)

    not_reached_input = recovery_summary.copy()
    not_reached_input["recovery_fraction"] = [0.0, 0.2, 0.4]
    not_reached = estimate_position_depth_threshold(not_reached_input, 0.9)
    assert np.isnan(not_reached.loc[0, "depth_flux_threshold"])
    assert not_reached.loc[0, "threshold_status"] == "not_reached"
