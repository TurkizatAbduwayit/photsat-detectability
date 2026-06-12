import numpy as np
import pandas as pd

from photsat.target_snr import (
    add_epoch_projected_expected_snr,
    add_phase_averaged_expected_snr,
    add_snr_screening_priority,
    combine_epoch_and_phase_snr,
    event_counts_and_snr_for_random_phases,
    expected_event_snr_from_band_counts,
)


def test_expected_event_snr_zero_counts():
    snr = expected_event_snr_from_band_counts(
        depth_flux=0.01,
        sigma_wide_frac=0.001,
        sigma_red_frac=0.001,
        n_wide_in_event_points=0,
        n_red_in_event_points=0,
    )

    assert snr == 0.0


def test_expected_event_snr_scales_with_depth():
    snr1 = expected_event_snr_from_band_counts(
        depth_flux=0.01,
        sigma_wide_frac=0.001,
        sigma_red_frac=0.002,
        n_wide_in_event_points=4,
        n_red_in_event_points=2,
    )
    snr2 = expected_event_snr_from_band_counts(
        depth_flux=0.02,
        sigma_wide_frac=0.001,
        sigma_red_frac=0.002,
        n_wide_in_event_points=4,
        n_red_in_event_points=2,
    )

    assert np.isclose(snr2, 2.0 * snr1)


def test_expected_event_snr_increases_with_counts():
    low = expected_event_snr_from_band_counts(
        depth_flux=0.01,
        sigma_wide_frac=0.001,
        sigma_red_frac=0.001,
        n_wide_in_event_points=1,
        n_red_in_event_points=1,
    )
    high = expected_event_snr_from_band_counts(
        depth_flux=0.01,
        sigma_wide_frac=0.001,
        sigma_red_frac=0.001,
        n_wide_in_event_points=4,
        n_red_in_event_points=4,
    )

    assert high > low


def test_add_epoch_projected_expected_snr_basic():
    frame = pd.DataFrame(
        {
            "target_id": ["a"],
            "target_name": ["A"],
            "gaia_g_mag": [10.0],
            "depth_flux": [0.01],
            "period_days": [10.0],
            "duration_days": [0.25],
            "n_observations": [10],
            "n_in_event_points": [3],
            "n_wide_in_event_points": [2],
            "n_red_in_event_points": [1],
        }
    )

    result = add_epoch_projected_expected_snr(frame)

    assert "epoch_expected_event_snr" in result.columns
    assert result.loc[0, "epoch_expected_event_snr"] > 0
    assert "epoch_snr_ge3" in result.columns
    assert "epoch_snr_quality_flags" in result.columns


def test_random_phase_snr_summary_bounds():
    summary = event_counts_and_snr_for_random_phases(
        time_days=np.array([0.0, 0.1, 1.0, 2.0]),
        bands=np.array(["WIDE", "RED", "WIDE", "RED"]),
        period_days=3.0,
        duration_days=0.25,
        depth_flux=0.01,
        sigma_wide_frac=0.001,
        sigma_red_frac=0.001,
        n_random_phases=100,
        random_seed=42,
    )

    assert 0.0 <= summary["phase_fraction_snr_ge5"] <= 1.0
    assert 0.0 <= summary["phase_fraction_ge1_event_point"] <= 1.0


def test_combine_epoch_and_phase_snr_preserves_rows():
    base = pd.DataFrame(
        {
            "target_index": [0, 1],
            "target_id": ["a", "b"],
            "target_name": ["A", "B"],
            "gaia_g_mag": [10.0, 11.0],
            "depth_flux": [0.01, 0.02],
            "period_days": [10.0, 20.0],
            "duration_days": [0.25, 0.5],
        }
    )
    epoch = base[["target_index"]].assign(epoch_expected_event_snr=[1.0, 2.0])
    phase = base[["target_index"]].assign(phase_snr_median=[1.5, 2.5])

    combined = combine_epoch_and_phase_snr(base, epoch, phase)

    assert len(combined) == len(base)
    assert combined["epoch_expected_event_snr"].tolist() == [1.0, 2.0]
    assert combined["phase_snr_median"].tolist() == [1.5, 2.5]


def test_phase_averaged_expected_snr_from_window():
    targets = pd.DataFrame(
        {
            "target_index": [0],
            "target_id": ["a"],
            "target_name": ["A"],
            "sky_position_key": ["k"],
            "gaia_g_mag": [10.0],
            "depth_flux": [0.01],
            "period_days": [3.0],
            "duration_days": [0.25],
        }
    )
    window = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                [
                    "2028-01-01 00:00:00",
                    "2028-01-01 02:24:00",
                    "2028-01-02 00:00:00",
                ]
            ),
            "photsat_band": ["WIDE", "RED", "WIDE"],
        }
    )

    result = add_phase_averaged_expected_snr(
        targets,
        {"k": window},
        n_random_phases=50,
        random_seed=7,
    )

    assert len(result) == 1
    assert "phase_snr_median" in result.columns
    assert 0.0 <= result.loc[0, "phase_fraction_snr_ge5"] <= 1.0


def test_screening_priority_no_detection_columns():
    frame = pd.DataFrame(
        {
            "target_id": ["a"],
            "target_name": ["A"],
            "n_observations": [10],
            "depth_flux": [0.01],
            "epoch_expected_event_snr": [8.0],
            "phase_snr_median": [6.0],
            "phase_fraction_snr_ge5": [0.4],
        }
    )

    ranked = add_snr_screening_priority(frame)

    assert "snr_screening_score" in ranked.columns
    assert "snr_screening_rank" in ranked.columns
    assert "detected" not in ranked.columns
    assert "detection_probability" not in ranked.columns
    assert "final_detectability" not in ranked.columns


def test_invalid_inputs_return_nan_or_flags():
    frame = pd.DataFrame(
        {
            "target_id": ["a", "b"],
            "target_name": ["A", "B"],
            "gaia_g_mag": [np.nan, 10.0],
            "depth_flux": [0.01, -0.1],
            "period_days": [10.0, 10.0],
            "duration_days": [0.25, 0.25],
            "n_observations": [5, 5],
            "n_in_event_points": [2, 2],
            "n_wide_in_event_points": [1, 1],
            "n_red_in_event_points": [1, 1],
        }
    )

    result = add_epoch_projected_expected_snr(frame)

    assert np.isnan(result.loc[0, "epoch_expected_event_snr"])
    assert result.loc[0, "missing_gaia_g"]
    assert np.isnan(result.loc[1, "epoch_expected_event_snr"])
    assert result.loc[1, "invalid_depth"]
