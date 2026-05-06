import numpy as np
import pandas as pd
import pytest

from photsat.events import (
    evaluate_epoch_grid,
    is_in_periodic_event,
    periodic_event_sampling_table,
    phase_fold_time_days,
    summarize_periodic_event_sampling,
    time_to_nearest_event_center_days,
    validate_periodic_event_parameters,
)


def test_phase_fold_time_days_returns_phase_between_zero_and_one():
    phases = phase_fold_time_days(
        time_days=np.array([0.0, 2.5, 5.0, 7.5, 10.0]),
        period_days=5.0,
        epoch_days=0.0,
    )

    assert np.all((0.0 <= phases) & (phases < 1.0))
    assert np.allclose(phases, [0.0, 0.5, 0.0, 0.5, 0.0])


def test_time_to_nearest_event_center_days():
    offsets = time_to_nearest_event_center_days(
        time_days=np.array([-0.2, 0.0, 0.2, 9.9, 10.0, 10.1]),
        period_days=10.0,
        epoch_days=0.0,
    )

    assert np.allclose(offsets, [-0.2, 0.0, 0.2, -0.1, 0.0, 0.1])


def test_is_in_periodic_event():
    mask = is_in_periodic_event(
        time_days=np.array([-0.6, -0.5, 0.0, 0.5, 0.6, 10.0]),
        period_days=10.0,
        epoch_days=0.0,
        duration_days=1.0,
    )

    assert np.array_equal(mask, [False, True, True, True, False, True])


def test_periodic_event_sampling_table_has_expected_columns():
    table = periodic_event_sampling_table(
        time_days=np.array([0.0, 0.1, 5.0]),
        period_days=10.0,
        epoch_days=0.0,
        duration_days=0.5,
    )

    assert isinstance(table, pd.DataFrame)
    assert list(table.columns) == [
        "time_day",
        "phase",
        "time_to_nearest_event_center_days",
        "nearest_event_index",
        "in_event",
    ]
    assert table["in_event"].tolist() == [True, True, False]


def test_summarize_periodic_event_sampling_counts_points_and_events():
    summary = summarize_periodic_event_sampling(
        time_days=np.array([0.0, 0.1, 10.0, 10.2, 20.6]),
        period_days=10.0,
        epoch_days=0.0,
        duration_days=0.5,
    )

    assert summary["n_observations"] == 5
    assert summary["n_in_event_points"] == 4
    assert summary["n_sampled_events"] == 2
    assert summary["max_points_in_single_event"] == 2
    assert summary["sampled_event_indices"] == [0, 1]


def test_evaluate_epoch_grid_returns_caught_column():
    grid = evaluate_epoch_grid(
        time_days=np.array([0.0, 10.0, 20.0]),
        period_days=10.0,
        duration_days=0.5,
        n_epochs=10,
        min_in_event_points=1,
        min_sampled_events=1,
    )

    assert len(grid) == 10
    assert "caught" in grid.columns
    assert grid["caught"].sum() >= 1


def test_validate_periodic_event_parameters_rejects_invalid_values():
    with pytest.raises(ValueError, match="period_days"):
        validate_periodic_event_parameters(0.0, 0.1)

    with pytest.raises(ValueError, match="duration_days"):
        validate_periodic_event_parameters(10.0, 0.0)

    with pytest.raises(ValueError, match="shorter"):
        validate_periodic_event_parameters(10.0, 10.0)


def test_time_values_must_be_one_dimensional():
    with pytest.raises(ValueError, match="one-dimensional"):
        phase_fold_time_days(
            time_days=np.array([[0.0, 1.0]]),
            period_days=10.0,
        )
