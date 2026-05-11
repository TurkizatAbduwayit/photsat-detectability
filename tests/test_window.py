"""Tests for PhotSat observation-window utilities."""

import numpy as np
import pandas as pd
import pytest

from photsat.window import (
    add_time_gaps,
    get_observation_times,
    summarize_observation_window,
)


def _sample_pointing() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                [
                    "2028-01-01 00:00:00",
                    "2028-01-01 00:01:00",
                    "2028-01-01 00:02:00",
                    "2028-01-01 00:03:00",
                ]
            ),
            "ra_deg": [10.0, 12.0, 20.0, 359.0],
            "dec_deg": [0.0, 0.0, 0.0, 0.0],
            "month": [1, 1, 1, 1],
        }
    )


def test_get_observation_times_returns_matching_rows():
    pointing = _sample_pointing()

    observations = get_observation_times(
        target_ra_deg=10.0,
        target_dec_deg=0.0,
        pointing=pointing,
        fov_radius_deg=4.0,
    )

    assert len(observations) == 2
    assert list(observations["ra_deg"]) == [10.0, 12.0]
    assert np.allclose(observations["angular_separation_deg"], [0.0, 2.0])
    assert "target_ra_deg" in observations.columns
    assert "target_dec_deg" in observations.columns


def test_get_observation_times_handles_ra_wraparound():
    pointing = _sample_pointing()

    observations = get_observation_times(
        target_ra_deg=1.0,
        target_dec_deg=0.0,
        pointing=pointing,
        fov_radius_deg=3.0,
    )

    assert len(observations) == 1
    assert observations.loc[0, "ra_deg"] == 359.0
    assert np.isclose(observations.loc[0, "angular_separation_deg"], 2.0)


def test_get_observation_times_returns_empty_dataframe_when_no_matches():
    pointing = _sample_pointing()

    observations = get_observation_times(
        target_ra_deg=200.0,
        target_dec_deg=0.0,
        pointing=pointing,
        fov_radius_deg=1.0,
    )

    assert len(observations) == 0
    assert "angular_separation_deg" in observations.columns


def test_get_observation_times_rejects_missing_columns():
    pointing = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2028-01-01 00:00:00"]),
            "ra_deg": [10.0],
        }
    )

    with pytest.raises(ValueError, match="Missing required pointing columns"):
        get_observation_times(
            target_ra_deg=10.0,
            target_dec_deg=0.0,
            pointing=pointing,
            fov_radius_deg=4.0,
        )


def test_get_observation_times_rejects_invalid_target_coordinates():
    pointing = _sample_pointing()

    with pytest.raises(ValueError, match="target_ra_deg"):
        get_observation_times(
            target_ra_deg=360.0,
            target_dec_deg=0.0,
            pointing=pointing,
            fov_radius_deg=4.0,
        )

    with pytest.raises(ValueError, match="target_dec_deg"):
        get_observation_times(
            target_ra_deg=10.0,
            target_dec_deg=91.0,
            pointing=pointing,
            fov_radius_deg=4.0,
        )


def test_get_observation_times_rejects_negative_fov_radius():
    pointing = _sample_pointing()

    with pytest.raises(ValueError, match="fov_radius_deg"):
        get_observation_times(
            target_ra_deg=10.0,
            target_dec_deg=0.0,
            pointing=pointing,
            fov_radius_deg=-1.0,
        )


def test_add_time_gaps():
    observations = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                [
                    "2028-01-01 00:00:00",
                    "2028-01-01 12:00:00",
                    "2028-01-02 00:00:00",
                ]
            )
        }
    )

    result = add_time_gaps(observations)

    assert np.isnan(result.loc[0, "gap_since_previous_days"])
    assert np.isclose(result.loc[1, "gap_since_previous_days"], 0.5)
    assert np.isclose(result.loc[2, "gap_since_previous_days"], 0.5)


def test_summarize_observation_window_nonempty():
    pointing = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                [
                    "2028-01-01 00:00:00",
                    "2028-01-01 12:00:00",
                    "2028-01-02 00:00:00",
                ]
            ),
            "ra_deg": [10.0, 11.0, 12.0],
            "dec_deg": [0.0, 0.0, 0.0],
        }
    )

    observations = get_observation_times(
        target_ra_deg=10.0,
        target_dec_deg=0.0,
        pointing=pointing,
        fov_radius_deg=3.0,
    )

    summary = summarize_observation_window(observations)

    assert summary["n_observations"] == 3
    assert summary["start_time"] == pd.Timestamp("2028-01-01 00:00:00")
    assert summary["end_time"] == pd.Timestamp("2028-01-02 00:00:00")
    assert summary["n_unique_days"] == 2
    assert np.isclose(summary["median_gap_days"], 0.5)
    assert np.isclose(summary["min_angular_separation_deg"], 0.0)
    assert np.isclose(summary["max_angular_separation_deg"], 2.0)


def test_summarize_observation_window_empty():
    observations = pd.DataFrame(
        {
            "timestamp": pd.to_datetime([]),
            "angular_separation_deg": [],
        }
    )

    summary = summarize_observation_window(observations)

    assert summary["n_observations"] == 0
    assert summary["start_time"] is None
    assert summary["end_time"] is None
    assert summary["n_unique_days"] == 0
    assert summary["median_gap_days"] is None


def test_get_observation_times_old_api_still_returns_diagnostics():
    pointing = _sample_pointing()

    observations = get_observation_times(
        target_ra_deg=10.0,
        target_dec_deg=0.0,
        pointing=pointing,
        fov_radius_deg=4.0,
    )

    assert len(observations) == 2
    assert list(observations["ra_deg"]) == [10.0, 12.0]
    assert "pointing_index" in observations.columns
    assert "in_fov" in observations.columns
    assert "fov_model_name" in observations.columns
    assert set(observations["fov_model_name"]) == {"circular"}


def test_get_observation_times_accepts_photsat_fov_model():
    from photsat.fov import PhotSatFOV

    pointing = _sample_pointing()
    model = PhotSatFOV()

    observations = get_observation_times(
        target_ra_deg=10.0,
        target_dec_deg=0.0,
        pointing=pointing,
        fov_model=model,
    )

    assert len(observations) == 2
    assert list(observations["ra_deg"]) == [10.0, 12.0]
    assert "target_offset_x_deg" in observations.columns
    assert "target_offset_y_deg" in observations.columns
    assert "fov_x_deg" in observations.columns
    assert "fov_y_deg" in observations.columns
    assert "photsat_band" in observations.columns
    assert set(observations["fov_model_name"]) == {"photsat_square"}


def test_summarize_observation_window_includes_photsat_fov_diagnostics():
    from photsat.fov import PhotSatFOV

    pointing = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                [
                    "2028-01-01 00:00:00",
                    "2028-01-01 00:01:00",
                    "2028-01-01 00:02:00",
                ]
            ),
            "ra_deg": [11.0, 9.0, 30.0],
            "dec_deg": [0.0, 0.0, 0.0],
            "month": [1, 1, 1],
        }
    )

    observations = get_observation_times(
        target_ra_deg=10.0,
        target_dec_deg=1.0,
        pointing=pointing,
        fov_model=PhotSatFOV(),
    )

    summary = summarize_observation_window(observations)

    assert summary["n_observations"] == 2
    assert summary["fov_model_names"] == "photsat_square"
    assert summary["n_wide_observations"] == 1
    assert summary["n_red_observations"] == 1
    assert summary["n_photsat_band_observations"] == 2
    assert summary["max_abs_fov_x_deg"] is not None
    assert summary["max_abs_fov_y_deg"] is not None
