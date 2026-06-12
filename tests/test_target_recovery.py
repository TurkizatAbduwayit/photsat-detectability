import numpy as np
import pandas as pd

from photsat.target_recovery import (
    add_alias_diagnostic_recovery_flags,
    build_target_recovery_trial_grid,
    run_single_target_recovery_trial,
    select_case_study_trials,
    summarize_target_recovery,
    validate_priority_recovery_targets,
)


def _targets():
    return pd.DataFrame(
        {
            "target_name": ["A", "B"],
            "ra_deg": [10.0, 20.0],
            "dec_deg": [1.0, 2.0],
            "gaia_g_mag": [9.0, 10.0],
            "period_days": [5.0, 8.0],
            "duration_days": [0.2, 0.3],
            "depth_flux": [0.01, 0.02],
            "epoch_projected_epoch_days_relative_to_time_zero": [1.0, 2.0],
            "snr_screening_rank": [1, 2],
            "snr_screening_score": [0.9, 0.8],
            "epoch_expected_event_snr": [10.0, 5.0],
            "phase_snr_median": [9.0, 4.0],
            "n_observations": [100, 80],
            "epoch_n_in_event_points": [4, 2],
            "epoch_n_wide_in_event_points": [3, 1],
            "epoch_n_red_in_event_points": [1, 1],
        }
    )


def test_validate_priority_recovery_targets_basic():
    validated = validate_priority_recovery_targets(_targets().iloc[[0]])

    assert validated.loc[0, "period_days"] == 5.0
    assert validated.loc[0, "epoch_days"] == 1.0
    assert validated.loc[0, "color_bin"] == "solar"
    assert validated.loc[0, "valid_module16_inputs"]


def test_build_target_recovery_trial_grid_count():
    grid = build_target_recovery_trial_grid(_targets(), random_seeds=[1, 2, 3])

    assert len(grid) == 6
    assert grid["trial_id"].is_unique
    assert grid["module16_trial_id"].is_unique


def test_build_trial_grid_preserves_target_metadata():
    grid = build_target_recovery_trial_grid(_targets().iloc[[0]], random_seeds=[7])
    row = grid.iloc[0]

    assert row["target_name"] == "A"
    assert row["period_days"] == 5.0
    assert row["depth_flux"] == 0.01
    assert row["epoch_days"] == 1.0
    assert row["random_seed"] == 7


def test_add_alias_diagnostic_recovery_flags():
    results = pd.DataFrame(
        {
            "best_period_days": [10.0],
            "period_days": [5.0],
            "period_recovered_within_tolerance": [False],
        }
    )

    flagged = add_alias_diagnostic_recovery_flags(
        results,
        diagnostic_alias_factors=(0.5, 1.0, 2.0),
        tolerance_fraction=0.02,
    )

    assert not flagged.loc[0, "period_recovered_within_tolerance"]
    assert flagged.loc[0, "diagnostic_period_recovered_with_aliases"]
    assert flagged.loc[0, "diagnostic_matched_alias_factor"] == 2.0


def test_summarize_target_recovery_fraction():
    results = pd.DataFrame(
        {
            "trial_id": [0, 1],
            "target_index": [0, 0],
            "target_id": ["a", "a"],
            "target_name": ["A", "A"],
            "ra_deg": [10.0, 10.0],
            "dec_deg": [1.0, 1.0],
            "gaia_g_mag": [9.0, 9.0],
            "period_days": [5.0, 5.0],
            "duration_days": [0.2, 0.2],
            "depth_flux": [0.01, 0.01],
            "n_observations": [100, 100],
            "epoch_expected_event_snr": [10.0, 10.0],
            "phase_snr_median": [9.0, 9.0],
            "snr_screening_rank": [1, 1],
            "snr_screening_score": [0.9, 0.9],
            "trial_status": ["ok", "ok"],
            "period_recovered_within_tolerance": [True, False],
            "diagnostic_period_recovered_with_aliases": [True, False],
            "best_period_days": [5.0, 4.0],
            "best_power_sde": [8.0, 3.0],
            "best_depth_snr": [7.0, 2.0],
            "expected_event_snr": [10.0, 10.0],
            "n_in_event_points": [4, 4],
        }
    )

    summary = summarize_target_recovery(results)

    assert summary.loc[0, "n_trials"] == 2
    assert summary.loc[0, "n_successful_trials"] == 2
    assert summary.loc[0, "n_period_recovered"] == 1
    assert summary.loc[0, "recovery_fraction"] == 0.5


def test_summarize_target_recovery_counts_skipped_and_errors():
    results = pd.DataFrame(
        {
            "trial_id": [0, 1, 2],
            "target_index": [0, 0, 0],
            "target_id": ["a", "a", "a"],
            "target_name": ["A", "A", "A"],
            "ra_deg": [10.0] * 3,
            "dec_deg": [1.0] * 3,
            "gaia_g_mag": [9.0] * 3,
            "period_days": [5.0] * 3,
            "duration_days": [0.2] * 3,
            "depth_flux": [0.01] * 3,
            "n_observations": [100] * 3,
            "epoch_expected_event_snr": [10.0] * 3,
            "phase_snr_median": [9.0] * 3,
            "snr_screening_rank": [1] * 3,
            "snr_screening_score": [0.9] * 3,
            "trial_status": ["ok", "skipped_no_observations", "error"],
            "period_recovered_within_tolerance": [False, False, False],
            "diagnostic_period_recovered_with_aliases": [False, False, False],
        }
    )

    summary = summarize_target_recovery(results)

    assert summary.loc[0, "n_successful_trials"] == 1
    assert summary.loc[0, "n_skipped_trials"] == 1
    assert summary.loc[0, "n_error_trials"] == 1


def test_no_detection_columns_created():
    grid = build_target_recovery_trial_grid(_targets(), random_seeds=[1])
    assert "detected" not in grid.columns
    assert "detection_probability" not in grid.columns
    assert "final_detectability" not in grid.columns

    summary = summarize_target_recovery(
        pd.DataFrame(
            {
                "trial_id": [0],
                "target_index": [0],
                "target_id": ["a"],
                "target_name": ["A"],
                "ra_deg": [10.0],
                "dec_deg": [1.0],
                "gaia_g_mag": [9.0],
                "period_days": [5.0],
                "duration_days": [0.2],
                "depth_flux": [0.01],
                "n_observations": [100],
                "epoch_expected_event_snr": [10.0],
                "phase_snr_median": [9.0],
                "snr_screening_rank": [1],
                "snr_screening_score": [0.9],
                "trial_status": ["ok"],
                "period_recovered_within_tolerance": [True],
                "diagnostic_period_recovered_with_aliases": [True],
            }
        )
    )
    assert "detected" not in summary.columns
    assert "detection_probability" not in summary.columns
    assert "final_detectability" not in summary.columns


def test_case_study_selection():
    results = pd.DataFrame(
        {
            "trial_id": [0, 1, 2],
            "target_index": [0, 1, 2],
            "target_name": ["A", "B", "C"],
            "trial_status": ["ok", "ok", "ok"],
            "period_recovered_within_tolerance": [True, False, False],
            "epoch_expected_event_snr": [8.0, 12.0, 6.0],
            "snr_screening_rank": [1, 2, 3],
            "random_seed": [1, 1, 1],
        }
    )

    selected = select_case_study_trials(results, n_recovered=1, n_nonrecovered_high_snr=1)

    assert len(selected) == 2
    assert "case_study_reason" in selected.columns


def test_missing_epoch_trial_is_skipped():
    trial = {
        "trial_id": 0,
        "target_index": 0,
        "target_id": "a",
        "target_name": "A",
        "ra_deg": 10.0,
        "dec_deg": 1.0,
        "sky_position_key": "k",
        "gaia_g_mag": 9.0,
        "color_bin": "solar",
        "period_days": 5.0,
        "duration_days": 0.2,
        "depth_flux": 0.01,
        "epoch_days": np.nan,
        "random_seed": 1,
    }
    window = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2028-01-01", "2028-01-02"]),
            "photsat_band": ["WIDE", "RED"],
        }
    )

    result = run_single_target_recovery_trial(
        window=window,
        trial=trial,
        periods=np.linspace(1.0, 10.0, 20),
        durations=np.array([0.1, 0.2]),
        objective="snr",
        method="fast",
        oversample=5,
        tolerance_fraction=0.02,
        allowed_alias_factors=(1.0,),
        time_zero=pd.Timestamp("2028-01-01"),
    )

    assert result["trial_status"] == "skipped_missing_epoch"
