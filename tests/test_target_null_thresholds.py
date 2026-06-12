import numpy as np
import pandas as pd

from photsat.target_null_thresholds import (
    apply_target_null_thresholds_to_recovery,
    build_target_null_trial_grid,
    summarize_target_null_thresholds,
    summarize_thresholded_recovery_by_snr_bin,
    summarize_thresholded_recovery_by_target,
)


def _targets():
    return pd.DataFrame(
        {
            "target_id": ["a", "b"],
            "target_name": ["A", "B"],
            "ra_deg": [10.0, 20.0],
            "dec_deg": [1.0, 2.0],
            "gaia_g_mag": [9.0, 10.0],
            "period_days": [5.0, 8.0],
            "duration_days": [0.2, 0.3],
            "depth_flux": [0.01, 0.02],
            "epoch_days": [1.0, 2.0],
            "sky_position_key": ["k1", "k2"],
            "snr_screening_rank": [1, 2],
            "snr_screening_score": [0.9, 0.8],
            "epoch_expected_event_snr": [10.0, 4.0],
            "phase_snr_median": [9.0, 3.0],
            "n_observations": [100, 80],
        }
    )


def _recovery_rows():
    return pd.DataFrame(
        {
            "trial_id": [0, 1],
            "target_index": [0, 1],
            "target_id": ["a", "b"],
            "target_name": ["A", "B"],
            "gaia_g_mag": [9.0, 10.0],
            "period_days": [5.0, 8.0],
            "duration_days": [0.2, 0.3],
            "depth_flux": [0.01, 0.02],
            "n_observations": [100, 80],
            "epoch_expected_event_snr": [10.0, 4.0],
            "phase_snr_median": [9.0, 3.0],
            "snr_screening_rank": [1, 2],
            "snr_screening_score": [0.9, 0.8],
            "random_seed": [1, 1],
            "trial_status": ["ok", "ok"],
            "period_recovered_within_tolerance": [True, True],
            "diagnostic_period_recovered_with_aliases": [True, True],
            "best_power_sde": [12.0, 8.0],
            "best_depth_snr": [10.0, 4.0],
        }
    )


def _threshold_rows():
    return pd.DataFrame(
        {
            "target_index": [0, 1],
            "target_id": ["a", "b"],
            "target_name": ["A", "B"],
            "ra_deg": [10.0, 20.0],
            "dec_deg": [1.0, 2.0],
            "gaia_g_mag": [9.0, 10.0],
            "color_bin": ["solar", "solar"],
            "best_power_sde_q95": [9.0, 7.0],
            "best_power_sde_q99": [11.0, 10.0],
            "best_depth_snr_q95": [8.0, 3.0],
            "best_depth_snr_q99": [9.0, 5.0],
        }
    )


def test_build_target_null_trial_grid_depth_zero():
    grid = build_target_null_trial_grid(_targets(), null_random_seeds=[1, 2, 3])

    assert len(grid) == 6
    assert np.allclose(grid["depth_flux"], 0.0)
    assert grid.loc[0, "depth_flux_original"] == 0.01


def test_summarize_target_null_thresholds_quantiles():
    null = pd.DataFrame(
        {
            "trial_id": [0, 1, 2],
            "target_index": [0, 0, 0],
            "target_id": ["a"] * 3,
            "target_name": ["A"] * 3,
            "ra_deg": [10.0] * 3,
            "dec_deg": [1.0] * 3,
            "gaia_g_mag": [9.0] * 3,
            "color_bin": ["solar"] * 3,
            "trial_status": ["ok"] * 3,
            "best_power_sde": [1.0, 2.0, 3.0],
            "best_depth_snr": [2.0, 3.0, 4.0],
            "best_power": [10.0, 11.0, 12.0],
            "best_depth_flux": [0.01, 0.02, 0.03],
        }
    )

    summary = summarize_target_null_thresholds(null)

    assert {"best_power_sde_q50", "best_power_sde_q95", "best_power_sde_q99"}.issubset(summary.columns)
    assert summary.loc[0, "best_power_sde_q99"] >= summary.loc[0, "best_power_sde_q95"]
    assert summary.loc[0, "best_power_sde_q95"] >= summary.loc[0, "best_power_sde_q50"]


def test_summarize_excludes_error_rows_from_quantiles():
    null = pd.DataFrame(
        {
            "trial_id": [0, 1, 2],
            "target_index": [0, 0, 0],
            "target_id": ["a"] * 3,
            "target_name": ["A"] * 3,
            "ra_deg": [10.0] * 3,
            "dec_deg": [1.0] * 3,
            "gaia_g_mag": [9.0] * 3,
            "color_bin": ["solar"] * 3,
            "trial_status": ["ok", "ok", "error"],
            "best_power_sde": [1.0, 3.0, 999.0],
            "best_depth_snr": [1.0, 3.0, 999.0],
            "best_power": [1.0, 3.0, 999.0],
            "best_depth_flux": [1.0, 3.0, 999.0],
        }
    )

    summary = summarize_target_null_thresholds(null)

    assert summary.loc[0, "best_power_sde_q99"] < 999.0
    assert summary.loc[0, "n_error_null_trials"] == 1


def test_apply_target_null_thresholds_preserves_row_count():
    thresholded = apply_target_null_thresholds_to_recovery(
        _recovery_rows(),
        _threshold_rows(),
    )

    assert len(thresholded) == len(_recovery_rows())


def test_apply_target_null_thresholds_flags():
    thresholded = apply_target_null_thresholds_to_recovery(
        _recovery_rows().iloc[[0]],
        _threshold_rows().iloc[[0]],
    )

    assert thresholded.loc[0, "passes_target_null_both_q99"]
    assert thresholded.loc[0, "primary_period_recovery_passes_q99_null"]


def test_missing_thresholds_do_not_pass():
    thresholded = apply_target_null_thresholds_to_recovery(
        _recovery_rows().iloc[[0]],
        _threshold_rows().iloc[0:0],
    )

    assert thresholded.loc[0, "missing_threshold_flag"]
    assert not thresholded.loc[0, "passes_target_null_both_q99"]
    assert not thresholded.loc[0, "primary_period_recovery_passes_q99_null"]


def test_q95_and_q99_flags_are_separate():
    recovery = _recovery_rows().iloc[[1]].copy()
    thresholds = _threshold_rows().iloc[[1]].copy()

    thresholded = apply_target_null_thresholds_to_recovery(recovery, thresholds)

    assert thresholded.loc[0, "passes_target_null_both_q95"]
    assert not thresholded.loc[0, "passes_target_null_both_q99"]


def test_no_detection_columns_created():
    thresholded = apply_target_null_thresholds_to_recovery(
        _recovery_rows(),
        _threshold_rows(),
    )

    assert "detected" not in thresholded.columns
    assert "detection_probability" not in thresholded.columns
    assert "final_detectability" not in thresholded.columns


def test_thresholded_summary_by_target_counts():
    thresholded = apply_target_null_thresholds_to_recovery(
        _recovery_rows(),
        _threshold_rows(),
    )
    summary = summarize_thresholded_recovery_by_target(thresholded)

    row = summary.loc[summary["target_index"] == 0].iloc[0]
    assert row["n_trials"] == 1
    assert row["n_primary_period_recovered"] == 1
    assert row["n_primary_recovery_passes_q99_null"] == 1
    assert row["primary_recovery_q99_null_fraction"] == 1.0


def test_snr_bin_summary():
    thresholded = apply_target_null_thresholds_to_recovery(
        _recovery_rows(),
        _threshold_rows(),
    )
    summary = summarize_thresholded_recovery_by_snr_bin(thresholded)

    assert set(summary["epoch_expected_event_snr_bin"].astype(str)) >= {"[3,5)", ">=10"}
