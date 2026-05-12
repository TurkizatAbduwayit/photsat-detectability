"""Tests for PhotSat observation-window utilities."""

import numpy as np
import pandas as pd
import pytest

from photsat.fov import PhotSatFOV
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


def test_get_observation_times_uses_photsat_fov_by_default():
    pointing = _sample_pointing()

    observations = get_observation_times(
        target_ra_deg=10.5,
        target_dec_deg=1.0,
        pointing=pointing,
    )

    assert len(observations) == 2
    assert list(observations["ra_deg"]) == [10.0, 12.0]
    assert np.all(observations["angular_separation_deg"] > 0.0)
    assert "pointing_index" in observations.columns
    assert "target_ra_deg" in observations.columns
    assert "target_dec_deg" in observations.columns
    assert "target_offset_x_deg" in observations.columns
    assert "target_offset_y_deg" in observations.columns
    assert "fov_x_deg" in observations.columns
    assert "fov_y_deg" in observations.columns
    assert "photsat_band" in observations.columns
    assert "is_sector_boundary" in observations.columns
    assert "boundary_policy" in observations.columns
    assert not observations["is_sector_boundary"].any()
    assert set(observations["boundary_policy"]) == {"exclude"}
    assert set(observations["fov_model_name"]) == {"photsat_square"}


def test_get_observation_times_handles_ra_wraparound():
    pointing = _sample_pointing()

    observations = get_observation_times(
        target_ra_deg=1.0,
        target_dec_deg=1.0,
        pointing=pointing,
    )

    assert len(observations) == 1
    assert observations.loc[0, "ra_deg"] == 359.0
    assert observations.loc[0, "angular_separation_deg"] < 3.0


def test_get_observation_times_excludes_sector_boundaries_by_default():
    pointing = _sample_pointing()

    observations = get_observation_times(
        target_ra_deg=10.0,
        target_dec_deg=0.0,
        pointing=pointing,
    )

    assert len(observations) == 0


def test_get_observation_times_returns_empty_dataframe_when_no_matches():
    pointing = _sample_pointing()

    observations = get_observation_times(
        target_ra_deg=200.0,
        target_dec_deg=0.0,
        pointing=pointing,
    )

    assert len(observations) == 0
    assert "angular_separation_deg" in observations.columns
    assert "photsat_band" in observations.columns


def test_get_observation_times_accepts_custom_photsat_fov_model():
    pointing = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2028-01-01 00:00:00", "2028-01-01 00:01:00"]),
            "ra_deg": [11.0, 9.0],
            "dec_deg": [0.0, 0.0],
        }
    )

    observations = get_observation_times(
        target_ra_deg=10.0,
        target_dec_deg=1.0,
        pointing=pointing,
        fov_model=PhotSatFOV(valid_bands=("WIDE",)),
    )

    assert len(observations) == 1
    assert observations.loc[0, "photsat_band"] == "WIDE"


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
        )


def test_get_observation_times_rejects_invalid_target_coordinates():
    pointing = _sample_pointing()

    with pytest.raises(ValueError, match="target_ra_deg"):
        get_observation_times(
            target_ra_deg=360.0,
            target_dec_deg=0.0,
            pointing=pointing,
        )

    with pytest.raises(ValueError, match="target_dec_deg"):
        get_observation_times(
            target_ra_deg=10.0,
            target_dec_deg=91.0,
            pointing=pointing,
        )


def test_get_observation_times_rejects_invalid_fov_model():
    pointing = _sample_pointing()

    with pytest.raises(TypeError, match="evaluate"):
        get_observation_times(
            target_ra_deg=10.0,
            target_dec_deg=0.0,
            pointing=pointing,
            fov_model=object(),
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
        target_ra_deg=10.5,
        target_dec_deg=1.0,
        pointing=pointing,
    )

    summary = summarize_observation_window(observations)

    assert summary["n_observations"] == 3
    assert summary["start_time"] == pd.Timestamp("2028-01-01 00:00:00")
    assert summary["end_time"] == pd.Timestamp("2028-01-02 00:00:00")
    assert summary["n_unique_days"] == 2
    assert np.isclose(summary["median_gap_days"], 0.5)
    assert summary["min_angular_separation_deg"] > 0.0
    assert summary["max_angular_separation_deg"] < 3.0
    assert summary["fov_model_names"] == "photsat_square"
    assert summary["n_photsat_band_observations"] == 3
    assert summary["n_sector_boundary_observations"] == 0


def test_summarize_observation_window_empty():
    observations = pd.DataFrame(
        {
            "timestamp": pd.to_datetime([]),
            "angular_separation_deg": [],
            "photsat_band": [],
        }
    )

    summary = summarize_observation_window(observations)

    assert summary["n_observations"] == 0
    assert summary["start_time"] is None
    assert summary["end_time"] is None
    assert summary["n_unique_days"] == 0
    assert summary["median_gap_days"] is None
