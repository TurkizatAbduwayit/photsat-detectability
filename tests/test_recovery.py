import numpy as np
import pandas as pd
import pytest

from photsat.recovery import (
    assess_period_recovery,
    bls_box_flux_model,
    find_best_bls_candidate,
    make_bls_duration_grid,
    make_bls_period_grid,
    phase_fold_time_to_transit_center_days,
    prepare_bls_light_curve,
    run_bls_periodogram,
    summarize_bls_recovery,
)


def _high_snr_synthetic_light_curve() -> pd.DataFrame:
    rng = np.random.default_rng(123)
    time_days = np.arange(0.0, 60.0, 0.05)
    period_days = 5.0
    duration_days = 0.30
    transit_time_days = 1.0
    depth_flux = 0.08
    sigma = np.full(time_days.shape, 0.003)

    offsets = (
        time_days - transit_time_days + 0.5 * period_days
    ) % period_days - 0.5 * period_days
    in_event = np.abs(offsets) <= 0.5 * duration_days

    noiseless_flux = np.ones_like(time_days)
    noiseless_flux[in_event] -= depth_flux
    noisy_flux = noiseless_flux + rng.normal(0.0, sigma)

    return pd.DataFrame(
        {
            "time_day": time_days,
            "noisy_flux": noisy_flux,
            "sigma_flux_fraction": sigma,
            "in_event": in_event,
        }
    )


def test_make_bls_period_grid_linear() -> None:
    grid = make_bls_period_grid(
        min_period_days=1.0,
        max_period_days=3.0,
        n_periods=3,
    )

    assert np.allclose(grid, np.array([1.0, 2.0, 3.0]))


def test_make_bls_period_grid_log_positive() -> None:
    grid = make_bls_period_grid(
        min_period_days=1.0,
        max_period_days=100.0,
        n_periods=5,
        spacing="log",
    )

    assert grid.shape == (5,)
    assert np.all(grid > 0.0)


def test_make_bls_period_grid_invalid_raises() -> None:
    with pytest.raises(ValueError, match="max_period_days"):
        make_bls_period_grid(
            min_period_days=3.0,
            max_period_days=1.0,
            n_periods=10,
        )


def test_make_bls_duration_grid_single_value() -> None:
    grid = make_bls_duration_grid(
        min_duration_days=0.25,
        max_duration_days=0.25,
        n_durations=1,
    )

    assert np.allclose(grid, np.array([0.25]))


def test_prepare_bls_light_curve_missing_column_raises() -> None:
    light_curve = _high_snr_synthetic_light_curve().drop(
        columns=["sigma_flux_fraction"]
    )

    with pytest.raises(ValueError, match="Missing required"):
        prepare_bls_light_curve(light_curve)


def test_prepare_bls_light_curve_nonpositive_sigma_raises() -> None:
    light_curve = _high_snr_synthetic_light_curve()
    light_curve.loc[0, "sigma_flux_fraction"] = 0.0

    with pytest.raises(ValueError, match="positive"):
        prepare_bls_light_curve(light_curve)


def test_run_bls_periodogram_returns_expected_columns() -> None:
    light_curve = _high_snr_synthetic_light_curve()
    periods = make_bls_period_grid(2.0, 8.0, n_periods=400)
    durations = np.array([0.2, 0.3, 0.4])

    periodogram = run_bls_periodogram(
        light_curve=light_curve,
        periods=periods,
        durations=durations,
    )

    expected_columns = {
        "period_days",
        "power",
        "duration_days",
        "transit_time_days",
        "depth_flux",
        "depth_err_flux",
        "depth_snr",
        "log_likelihood",
        "power_sde",
    }

    assert expected_columns.issubset(periodogram.columns)
    assert len(periodogram) == len(periods)
    assert np.isfinite(periodogram["power"]).all()


def test_find_best_bls_candidate_returns_max_power_row() -> None:
    periodogram = pd.DataFrame(
        {
            "period_days": [1.0, 2.0, 3.0],
            "power": [2.0, 5.0, 1.0],
            "power_sde": [0.0, 1.0, -1.0],
            "duration_days": [0.1, 0.2, 0.3],
            "transit_time_days": [0.0, 0.1, 0.2],
            "depth_flux": [0.01, 0.02, 0.03],
        }
    )

    best = find_best_bls_candidate(periodogram)

    assert best["best_row_index"] == 1
    assert best["best_period_days"] == 2.0
    assert best["best_power"] == 5.0


def test_summarize_bls_recovery_recovers_high_snr_period() -> None:
    light_curve = _high_snr_synthetic_light_curve()
    periods = make_bls_period_grid(2.0, 8.0, n_periods=800)
    durations = np.array([0.2, 0.3, 0.4])

    periodogram = run_bls_periodogram(
        light_curve=light_curve,
        periods=periods,
        durations=durations,
    )
    summary = summarize_bls_recovery(
        periodogram=periodogram,
        injected_period_days=5.0,
        injected_duration_days=0.3,
        injected_depth_flux=0.08,
        tolerance_fraction=0.02,
    )

    assert summary["period_recovered_within_tolerance"]
    assert summary["period_fractional_error"] < 0.02
    assert summary["best_power_sde"] > 0.0


def test_assess_period_recovery_accepts_requested_alias() -> None:
    diagnostics = assess_period_recovery(
        recovered_period_days=15.0,
        injected_period_days=30.0,
        tolerance_fraction=0.01,
        allowed_alias_factors=(1.0, 0.5),
    )

    assert diagnostics["period_recovered_within_tolerance"]
    assert diagnostics["matched_alias_factor"] == 0.5


def test_phase_fold_time_to_transit_center_days() -> None:
    offsets = phase_fold_time_to_transit_center_days(
        time_days=np.array([0.0, 0.1, 1.0]),
        period_days=2.0,
        transit_time_days=0.0,
    )

    assert np.allclose(offsets, np.array([0.0, 0.1, -1.0]))


def test_bls_box_flux_model() -> None:
    flux = bls_box_flux_model(
        time_days=np.array([0.0, 0.1, 1.0]),
        period_days=2.0,
        duration_days=0.3,
        transit_time_days=0.0,
        depth_flux=0.1,
    )

    assert np.allclose(flux, np.array([0.9, 0.9, 1.0]))


def test_bls_box_flux_model_invalid_depth_raises() -> None:
    with pytest.raises(ValueError, match="depth_flux"):
        bls_box_flux_model(
            time_days=np.array([0.0]),
            period_days=2.0,
            duration_days=0.3,
            transit_time_days=0.0,
            depth_flux=-0.1,
        )
