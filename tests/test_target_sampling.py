import numpy as np
import pandas as pd

from photsat.target_sampling import (
    attach_window_summary_to_targets,
    evaluate_phase_averaged_event_sampling,
    event_counts_for_epoch,
    make_unique_sky_positions,
    project_epoch_to_time_zero_days,
    rank_targets_by_sampling,
)


def _target_frame(duration_days=0.25):
    return pd.DataFrame(
        {
            "target_id": ["target_a"],
            "target_name": ["Target A"],
            "ra_deg": [10.0],
            "dec_deg": [1.0],
            "gaia_g_mag": [10.0],
            "period_days": [10.0],
            "duration_days": [duration_days],
            "depth_flux": [0.01],
            "epoch_raw_value": [2462000.5],
        }
    )


def _window():
    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                [
                    "2028-01-01 00:00:00",
                    "2028-01-01 02:24:00",
                    "2028-01-01 04:48:00",
                    "2028-01-06 00:00:00",
                ]
            ),
            "photsat_band": ["WIDE", "RED", "WIDE", "RED"],
        }
    )


def test_project_epoch_to_time_zero_days_jd_like():
    time_zero = pd.Timestamp("2028-01-01 00:00:00")
    epoch = time_zero.to_julian_date() + 23.5

    projected = project_epoch_to_time_zero_days(
        epoch_raw_value=epoch,
        period_days=10.0,
        time_zero=time_zero,
    )

    assert 0.0 <= projected < 10.0
    assert projected == 3.5


def test_event_counts_for_epoch_basic():
    counts = event_counts_for_epoch(
        time_days=np.array([0.0, 0.1, 0.2, 5.0]),
        bands=np.array(["WIDE", "RED", "WIDE", "RED"]),
        period_days=10.0,
        duration_days=0.25,
        epoch_days=0.0,
    )

    assert counts["n_in_event_points"] >= 1
    assert counts["has_ge1_event_point"]
    assert counts["n_observations"] == 4


def test_phase_averaged_sampling_monotonic_duration():
    short_targets = _target_frame(duration_days=0.1)
    long_targets = _target_frame(duration_days=0.5)
    key = make_unique_sky_positions(short_targets).iloc[0]["sky_position_key"]
    windows = {key: _window()}

    short = evaluate_phase_averaged_event_sampling(
        short_targets,
        windows,
        n_random_phases=500,
        random_seed=123,
    )
    long = evaluate_phase_averaged_event_sampling(
        long_targets,
        windows,
        n_random_phases=500,
        random_seed=123,
    )

    assert (
        long.loc[0, "fraction_random_phases_with_ge1_event_point"]
        >= short.loc[0, "fraction_random_phases_with_ge1_event_point"]
    )


def test_make_unique_sky_positions_groups_duplicate_hosts():
    targets = pd.DataFrame(
        {
            "target_id": ["a", "b"],
            "target_name": ["A", "B"],
            "ra_deg": [10.0, 10.0],
            "dec_deg": [1.0, 1.0],
            "gaia_g_mag": [10.0, 11.0],
            "period_days": [10.0, 20.0],
            "duration_days": [0.2, 0.3],
            "depth_flux": [0.01, 0.02],
        }
    )

    unique = make_unique_sky_positions(targets)

    assert len(unique) == 1
    assert unique.loc[0, "n_targets_at_position"] == 2


def test_empty_window_sampling_returns_zero():
    counts = event_counts_for_epoch(
        time_days=np.array([]),
        bands=np.array([]),
        period_days=10.0,
        duration_days=0.25,
        epoch_days=0.0,
    )

    assert counts["n_observations"] == 0
    assert counts["n_in_event_points"] == 0
    assert not counts["has_ge1_event_point"]


def test_attach_window_summary_to_targets():
    targets = pd.DataFrame(
        {
            "target_id": ["a", "b"],
            "target_name": ["A", "B"],
            "ra_deg": [10.0, 10.0],
            "dec_deg": [1.0, 1.0],
            "gaia_g_mag": [10.0, 11.0],
            "period_days": [10.0, 20.0],
            "duration_days": [0.2, 0.3],
            "depth_flux": [0.01, 0.02],
        }
    )
    key = make_unique_sky_positions(targets).iloc[0]["sky_position_key"]
    window_summary = pd.DataFrame(
        {
            "sky_position_key": [key],
            "ra_deg": [10.0],
            "dec_deg": [1.0],
            "n_observations": [7],
            "has_observations": [True],
        }
    )

    attached = attach_window_summary_to_targets(targets, window_summary)

    assert len(attached) == 2
    assert attached["n_observations"].tolist() == [7, 7]


def test_rank_targets_by_sampling_no_detection_claim():
    summary = pd.DataFrame(
        {
            "target_id": ["a", "b"],
            "target_name": ["A", "B"],
            "n_observations": [10, 2],
            "depth_flux": [0.02, 0.005],
            "gaia_g_mag": [9.0, 13.0],
            "epoch_projected_has_ge1_event_point": [True, False],
            "phase_avg_fraction_random_phases_with_ge1_event_point": [0.3, 0.1],
            "phase_avg_fraction_random_phases_with_ge3_event_points": [0.2, 0.0],
        }
    )

    ranked = rank_targets_by_sampling(summary)

    assert "sampling_priority_score" in ranked.columns
    assert "sampling_rank" in ranked.columns
    assert "detected" not in ranked.columns
    assert "detection_probability" not in ranked.columns
    assert "recovery_fraction" not in ranked.columns
