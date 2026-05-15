import numpy as np
import pandas as pd
import pytest

from photsat.fov import PhotSatFOV
from photsat.sky_sampling import (
    compute_sky_position_windows,
    evaluate_sky_position_event_grid,
    make_sky_position_grid,
    select_representative_sky_positions,
    summarize_sky_position_event_grid,
    summarize_sky_position_windows,
)


def test_make_sky_position_grid_row_count_and_columns():
    grid = make_sky_position_grid([0.0, 30.0], [-30.0, 30.0])

    assert len(grid) == 4
    assert list(grid.columns) == ["sky_position_id", "ra_deg", "dec_deg"]
    assert grid["sky_position_id"].tolist() == [
        "sky_000",
        "sky_001",
        "sky_002",
        "sky_003",
    ]
    assert grid["ra_deg"].tolist() == [0.0, 0.0, 30.0, 30.0]
    assert grid["dec_deg"].tolist() == [-30.0, 30.0, -30.0, 30.0]


def test_make_sky_position_grid_normalizes_ra():
    grid = make_sky_position_grid([-10.0, 360.0, 370.0], [0.0])

    assert grid["ra_deg"].tolist() == [350.0, 0.0, 10.0]


def test_make_sky_position_grid_rejects_invalid_dec():
    with pytest.raises(ValueError, match="Dec"):
        make_sky_position_grid([0.0], [100.0])

    with pytest.raises(ValueError, match="Dec"):
        make_sky_position_grid([0.0], [-100.0])


def test_compute_sky_position_windows_returns_dict():
    pointing = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2028-01-01 00:00:00", "2028-01-01 12:00:00"]),
            "ra_deg": [10.0, 11.0],
            "dec_deg": [0.0, 0.0],
        }
    )
    sky_positions = pd.DataFrame(
        {
            "sky_position_id": ["a", "b"],
            "ra_deg": [10.5, 50.0],
            "dec_deg": [1.0, 20.0],
        }
    )

    windows = compute_sky_position_windows(
        pointing=pointing,
        sky_positions=sky_positions,
        fov_model=PhotSatFOV(boundary_policy="assign"),
    )

    assert isinstance(windows, dict)
    assert set(windows) == {"a", "b"}
    assert all(isinstance(value, pd.DataFrame) for value in windows.values())


def test_summarize_sky_position_windows_handles_nonempty_and_empty():
    sky_positions = pd.DataFrame(
        {
            "sky_position_id": ["nonempty", "empty"],
            "ra_deg": [10.0, 20.0],
            "dec_deg": [0.0, 5.0],
        }
    )
    nonempty_window = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                [
                    "2028-01-01 00:00:00",
                    "2028-01-02 00:00:00",
                    "2028-01-03 00:00:00",
                ]
            ),
            "angular_separation_deg": [1.0, 2.0, 3.0],
            "photsat_band": ["WIDE", "RED", "WIDE"],
            "fov_model_name": ["photsat_square"] * 3,
            "fov_x_deg": [1.0, 2.0, 3.0],
            "fov_y_deg": [1.0, 2.0, 3.0],
        }
    )
    windows = {
        "nonempty": nonempty_window,
        "empty": pd.DataFrame(),
    }

    summary = summarize_sky_position_windows(sky_positions, windows)

    nonempty = summary.loc[summary["sky_position_id"] == "nonempty"].iloc[0]
    empty = summary.loc[summary["sky_position_id"] == "empty"].iloc[0]

    assert nonempty["n_observations"] == 3
    assert nonempty["wide_fraction"] == pytest.approx(2 / 3)
    assert nonempty["red_fraction"] == pytest.approx(1 / 3)
    assert bool(nonempty["has_observations"])
    assert empty["n_observations"] == 0
    assert not bool(empty["has_observations"])
    assert np.isnan(empty["wide_fraction"])


def test_evaluate_sky_position_event_grid_creates_expected_rows():
    sky_positions = pd.DataFrame(
        {
            "sky_position_id": ["a", "b"],
            "ra_deg": [10.0, 20.0],
            "dec_deg": [0.0, 5.0],
        }
    )
    window = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                [
                    "2028-01-01",
                    "2028-01-02",
                    "2028-01-03",
                    "2028-01-04",
                ]
            ),
            "photsat_band": ["WIDE", "RED", "WIDE", "RED"],
        }
    )
    windows = {"a": window, "b": window}

    event_grid = evaluate_sky_position_event_grid(
        sky_positions=sky_positions,
        observation_windows=windows,
        period_days_values=[4.0],
        duration_days_values=[1.0],
        n_epoch_samples=2,
    )

    required_columns = {
        "sky_position_id",
        "period_days",
        "duration_days",
        "epoch_days",
        "n_in_event_points",
        "n_out_event_points",
        "n_wide_in_event_points",
        "n_red_in_event_points",
        "fraction_in_event",
    }
    assert len(event_grid) == 4
    assert required_columns.issubset(event_grid.columns)
    assert (event_grid["n_in_event_points"] >= 0).all()
    assert (
        event_grid["n_out_event_points"] + event_grid["n_in_event_points"]
        == event_grid["n_observations"]
    ).all()


def test_evaluate_sky_position_event_grid_rejects_ambiguous_epoch_input():
    sky_positions = make_sky_position_grid([0.0], [0.0])
    windows = {"sky_000": pd.DataFrame()}

    with pytest.raises(ValueError, match="either"):
        evaluate_sky_position_event_grid(
            sky_positions=sky_positions,
            observation_windows=windows,
            period_days_values=[4.0],
            duration_days_values=[1.0],
            epoch_days_values=[0.0],
            n_epoch_samples=2,
        )


def test_summarize_sky_position_event_grid_aggregates_correctly():
    event_grid = pd.DataFrame(
        {
            "sky_position_id": ["a", "a", "a"],
            "ra_deg": [10.0, 10.0, 10.0],
            "dec_deg": [0.0, 0.0, 0.0],
            "period_days": [4.0, 4.0, 4.0],
            "duration_days": [1.0, 1.0, 1.0],
            "n_epoch_samples": [3, 3, 3],
            "n_observations": [5, 5, 5],
            "n_in_event_points": [0, 1, 3],
            "n_wide_in_event_points": [0, 1, 2],
            "n_red_in_event_points": [0, 0, 1],
            "fraction_in_event": [0.0, 0.2, 0.6],
        }
    )

    summary = summarize_sky_position_event_grid(event_grid)
    row = summary.iloc[0]

    assert row["mean_n_in_event_points"] == pytest.approx(4 / 3)
    assert row["min_n_in_event_points"] == 0
    assert row["max_n_in_event_points"] == 3
    assert row["fraction_epochs_with_ge1_event_point"] == pytest.approx(2 / 3)


def test_select_representative_sky_positions_returns_unique_positions():
    summary = pd.DataFrame(
        {
            "sky_position_id": ["a", "b", "c", "d"],
            "ra_deg": [0.0, 30.0, 60.0, 90.0],
            "dec_deg": [0.0, 10.0, 20.0, 30.0],
            "n_observations": [10, 100, 40, 1],
            "max_gap_days": [5.0, 2.0, 8.0, 1.0],
            "wide_fraction": [0.5, 0.7, 0.4, 0.1],
            "red_fraction": [0.5, 0.3, 0.6, 0.9],
        }
    )

    selected = select_representative_sky_positions(
        summary,
        max_positions=4,
        include_position_ids=["c"],
    )

    assert selected["sky_position_id"].is_unique
    assert "representative_reason" in selected.columns
    assert "c" in selected["sky_position_id"].tolist()


def test_wide_red_counts_ignore_boundary_and_out_rows():
    sky_positions = pd.DataFrame(
        {
            "sky_position_id": ["diagnostic"],
            "ra_deg": [10.0],
            "dec_deg": [0.0],
        }
    )
    window = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                [
                    "2028-01-01",
                    "2028-01-02",
                    "2028-01-03",
                    "2028-01-04",
                ]
            ),
            "photsat_band": ["WIDE", "RED", "BOUNDARY", "OUT"],
            "angular_separation_deg": [1.0, 1.0, 1.0, 1.0],
            "fov_model_name": ["diagnostic"] * 4,
            "fov_x_deg": [1.0, -1.0, 0.0, 10.0],
            "fov_y_deg": [1.0, -1.0, 0.0, 10.0],
        }
    )

    summary = summarize_sky_position_windows(
        sky_positions,
        {"diagnostic": window},
    )
    row = summary.iloc[0]

    assert row["n_wide_observations"] == 1
    assert row["n_red_observations"] == 1
    assert row["n_photsat_band_observations"] == 2
    assert row["wide_fraction"] == pytest.approx(0.25)
    assert row["red_fraction"] == pytest.approx(0.25)
