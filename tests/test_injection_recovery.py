import numpy as np
import pandas as pd
import pytest

from photsat.injection_recovery import (
    estimate_recovery_depth_threshold,
    expand_parameter_grid,
    run_injection_recovery_grid,
    run_single_injection_recovery_trial,
    summarize_recovery_grid,
)


def _synthetic_observations(n_points: int = 80) -> pd.DataFrame:
    timestamps = pd.Timestamp("2028-01-01") + pd.to_timedelta(
        np.linspace(0.0, 60.0, n_points), unit="D"
    )
    bands = np.where(np.arange(n_points) % 2 == 0, "WIDE", "RED")
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "photsat_band": bands,
            "angular_separation_deg": np.linspace(0.1, 1.0, n_points),
            "fov_x_deg": np.linspace(-1.0, 1.0, n_points),
            "fov_y_deg": np.linspace(1.0, -1.0, n_points),
        }
    )


def _single_trial() -> dict[str, object]:
    return {
        "trial_id": 0,
        "gaia_g_mag": 8.0,
        "color_bin": "solar",
        "period_days": 5.0,
        "duration_days": 0.5,
        "depth_flux": 0.1,
        "epoch_days": 0.0,
        "random_seed": 1,
    }


def test_expand_parameter_grid_row_count_and_columns() -> None:
    grid = expand_parameter_grid(
        magnitude_values=[10.0, 12.0],
        color_bins=["solar"],
        period_days_values=[10.0, 20.0],
        duration_days_values=[0.25],
        depth_flux_values=[0.01, 0.03],
        epoch_days_values=[0.0, 1.0],
        random_seeds=[1, 2],
    )

    assert len(grid) == 2 * 1 * 2 * 1 * 2 * 2 * 2
    assert list(grid.columns) == [
        "trial_id",
        "gaia_g_mag",
        "color_bin",
        "period_days",
        "duration_days",
        "depth_flux",
        "epoch_days",
        "random_seed",
    ]
    assert grid["random_seed"].tolist()[:2] == [1, 2]


def test_expand_parameter_grid_rejects_invalid_depth() -> None:
    with pytest.raises(ValueError, match="depth_flux"):
        expand_parameter_grid(
            magnitude_values=[10.0],
            color_bins=["solar"],
            period_days_values=[10.0],
            duration_days_values=[0.25],
            depth_flux_values=[-0.01],
            epoch_days_values=[0.0],
            random_seeds=[1],
        )

    with pytest.raises(ValueError, match="depth_flux"):
        expand_parameter_grid(
            magnitude_values=[10.0],
            color_bins=["solar"],
            period_days_values=[10.0],
            duration_days_values=[0.25],
            depth_flux_values=[1.1],
            epoch_days_values=[0.0],
            random_seeds=[1],
        )


def test_expand_parameter_grid_rejects_duration_not_shorter_than_period() -> None:
    with pytest.raises(ValueError, match="shorter"):
        expand_parameter_grid(
            magnitude_values=[10.0],
            color_bins=["solar"],
            period_days_values=[10.0],
            duration_days_values=[10.0],
            depth_flux_values=[0.01],
            epoch_days_values=[0.0],
            random_seeds=[1],
        )


def test_expand_parameter_grid_epoch_sampling_is_per_period() -> None:
    grid = expand_parameter_grid(
        magnitude_values=[10.0],
        color_bins=["solar"],
        period_days_values=[10.0, 20.0],
        duration_days_values=[0.25],
        depth_flux_values=[0.01],
        n_epoch_samples=4,
        random_seeds=[1],
    )

    epochs_p10 = grid.loc[grid["period_days"] == 10.0, "epoch_days"].to_numpy()
    epochs_p20 = grid.loc[grid["period_days"] == 20.0, "epoch_days"].to_numpy()

    assert np.allclose(epochs_p10, [0.0, 2.5, 5.0, 7.5])
    assert np.allclose(epochs_p20, [0.0, 5.0, 10.0, 15.0])


def test_expand_parameter_grid_rejects_ambiguous_epoch_inputs() -> None:
    with pytest.raises(ValueError, match="either epoch_days_values"):
        expand_parameter_grid(
            magnitude_values=[10.0],
            color_bins=["solar"],
            period_days_values=[10.0],
            duration_days_values=[0.25],
            depth_flux_values=[0.01],
            epoch_days_values=[0.0],
            n_epoch_samples=2,
            random_seeds=[1],
        )


def test_run_single_injection_recovery_trial_returns_expected_keys() -> None:
    result = run_single_injection_recovery_trial(
        observations=_synthetic_observations(),
        trial=_single_trial(),
        periods=np.linspace(2.0, 8.0, 80),
        durations=[0.25, 0.5],
        time_zero="2028-01-01",
        tolerance_fraction=0.05,
    )

    for key in [
        "trial_id",
        "n_observations",
        "n_in_event_points",
        "expected_event_snr",
        "best_period_days",
        "best_duration_days",
        "best_transit_time_days",
        "best_depth_flux",
        "best_power",
        "best_power_sde",
        "best_depth_snr",
        "period_fractional_error",
        "period_recovered_within_tolerance",
        "trial_status",
    ]:
        assert key in result

    assert result["n_observations"] == len(_synthetic_observations())
    assert result["n_in_event_points"] > 0
    assert result["expected_event_snr"] > 0.0
    assert isinstance(result["period_recovered_within_tolerance"], bool)
    assert result["trial_status"] == "ok"


def test_run_injection_recovery_grid_runs_all_trials() -> None:
    grid = expand_parameter_grid(
        magnitude_values=[8.0],
        color_bins=["solar"],
        period_days_values=[5.0],
        duration_days_values=[0.5],
        depth_flux_values=[0.05, 0.1],
        epoch_days_values=[0.0],
        random_seeds=[1, 2],
    )

    results = run_injection_recovery_grid(
        observations=_synthetic_observations(),
        trial_grid=grid,
        periods=np.linspace(2.0, 8.0, 60),
        durations=[0.25, 0.5],
        time_zero="2028-01-01",
    )

    assert len(results) == len(grid)
    assert "trial_status" in results.columns
    assert set(results["trial_status"]) == {"ok"}


def test_run_injection_recovery_grid_records_invalid_band_failure() -> None:
    observations = _synthetic_observations()
    observations.loc[0, "photsat_band"] = "BOUNDARY"
    grid = pd.DataFrame([_single_trial()])

    results = run_injection_recovery_grid(
        observations=observations,
        trial_grid=grid,
        periods=np.linspace(2.0, 8.0, 20),
        durations=[0.5],
        time_zero="2028-01-01",
    )

    assert results.loc[0, "trial_status"] == "error"
    assert "WIDE/RED" in results.loc[0, "error_message"]


def test_summarize_recovery_grid_fraction_and_medians() -> None:
    results = pd.DataFrame(
        {
            "trial_id": [0, 1, 2, 3],
            "gaia_g_mag": [10.0, 10.0, 10.0, 10.0],
            "color_bin": ["solar"] * 4,
            "period_days": [10.0] * 4,
            "duration_days": [0.25] * 4,
            "depth_flux": [0.01] * 4,
            "trial_status": ["ok", "ok", "ok", "error"],
            "period_recovered_within_tolerance": [True, False, True, True],
            "expected_event_snr": [1.0, 2.0, 3.0, 100.0],
            "n_in_event_points": [2, 4, 6, 8],
            "best_power_sde": [5.0, 6.0, 7.0, np.nan],
            "best_depth_snr": [2.0, 4.0, 6.0, np.nan],
        }
    )

    summary = summarize_recovery_grid(results)

    assert len(summary) == 1
    assert summary.loc[0, "n_trials"] == 4
    assert summary.loc[0, "n_successful_trials"] == 3
    assert summary.loc[0, "n_recovered"] == 2
    assert np.isclose(summary.loc[0, "recovery_fraction"], 0.5)
    assert np.isfinite(summary.loc[0, "median_expected_event_snr"])


def test_estimate_recovery_depth_threshold() -> None:
    summary = pd.DataFrame(
        {
            "gaia_g_mag": [10.0, 10.0, 10.0, 12.0, 12.0],
            "color_bin": ["solar"] * 5,
            "period_days": [30.0] * 5,
            "duration_days": [0.25] * 5,
            "depth_flux": [0.003, 0.01, 0.03, 0.003, 0.01],
            "recovery_fraction": [0.1, 0.6, 0.9, 0.0, 0.2],
        }
    )

    depth50 = estimate_recovery_depth_threshold(summary, threshold_fraction=0.5)
    depth90 = estimate_recovery_depth_threshold(summary, threshold_fraction=0.9)

    row10_50 = depth50.loc[depth50["gaia_g_mag"] == 10.0].iloc[0]
    row12_50 = depth50.loc[depth50["gaia_g_mag"] == 12.0].iloc[0]
    row10_90 = depth90.loc[depth90["gaia_g_mag"] == 10.0].iloc[0]

    assert np.isclose(row10_50["depth_flux_threshold"], 0.01)
    assert row10_50["threshold_status"] == "reached"
    assert np.isnan(row12_50["depth_flux_threshold"])
    assert row12_50["threshold_status"] == "not_reached"
    assert np.isclose(row10_90["depth_flux_threshold"], 0.03)


def test_estimate_recovery_depth_threshold_rejects_bad_threshold() -> None:
    with pytest.raises(ValueError, match="threshold_fraction"):
        estimate_recovery_depth_threshold(
            pd.DataFrame(
                {
                    "gaia_g_mag": [10.0],
                    "color_bin": ["solar"],
                    "period_days": [10.0],
                    "duration_days": [0.25],
                    "depth_flux": [0.01],
                    "recovery_fraction": [0.5],
                }
            ),
            threshold_fraction=1.5,
        )
