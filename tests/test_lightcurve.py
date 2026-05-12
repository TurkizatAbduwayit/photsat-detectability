import numpy as np
import pandas as pd
import pytest

from photsat.lightcurve import (
    add_gaussian_noise,
    box_event_flux_model,
    sigma_flux_for_observations,
    simulate_photsat_light_curve,
    summarize_synthetic_light_curve,
)


def _example_observations() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2028-01-01", periods=6, freq="1D"),
            "photsat_band": ["WIDE", "RED", "WIDE", "RED", "WIDE", "RED"],
            "angular_separation_deg": np.linspace(0.1, 0.6, 6),
            "fov_x_deg": np.linspace(-1.0, 1.0, 6),
            "fov_y_deg": np.linspace(1.0, -1.0, 6),
        }
    )


def test_box_event_flux_model_no_event_points() -> None:
    flux, in_event = box_event_flux_model(
        time_days=np.array([1.0, 2.0, 3.0]),
        period_days=10.0,
        epoch_days=0.0,
        duration_days=0.1,
        depth_flux=0.01,
    )

    assert np.all(flux == 1.0)
    assert not in_event.any()


def test_box_event_flux_model_event_points() -> None:
    flux, in_event = box_event_flux_model(
        time_days=np.array([-0.05, 0.0, 0.05, 1.0]),
        period_days=10.0,
        epoch_days=0.0,
        duration_days=0.2,
        depth_flux=0.02,
    )

    assert np.array_equal(in_event, np.array([True, True, True, False]))
    assert np.allclose(flux[in_event], 0.98)
    assert np.allclose(flux[~in_event], 1.0)


@pytest.mark.parametrize("bad_depth", [-0.01, 1.01])
def test_box_event_flux_model_invalid_depth_raises(bad_depth: float) -> None:
    with pytest.raises(ValueError, match="depth_flux"):
        box_event_flux_model(
            time_days=np.array([0.0]),
            period_days=10.0,
            epoch_days=0.0,
            duration_days=0.2,
            depth_flux=bad_depth,
        )


def test_sigma_flux_for_observations_wide_red_positive() -> None:
    observations = _example_observations()

    sigma = sigma_flux_for_observations(
        observations=observations,
        magnitude=10.0,
        color_bin="solar",
    )

    assert sigma.shape == (len(observations),)
    assert np.all(sigma > 0.0)


@pytest.mark.parametrize("bad_band", ["BOUNDARY", "OUT"])
def test_sigma_flux_for_observations_invalid_band_raises(bad_band: str) -> None:
    observations = _example_observations()
    observations.loc[0, "photsat_band"] = bad_band

    with pytest.raises(ValueError, match="WIDE/RED"):
        sigma_flux_for_observations(
            observations=observations,
            magnitude=10.0,
            color_bin="solar",
        )


def test_sigma_flux_for_observations_missing_band_column_raises() -> None:
    observations = _example_observations().drop(columns=["photsat_band"])

    with pytest.raises(ValueError, match="photsat_band"):
        sigma_flux_for_observations(
            observations=observations,
            magnitude=10.0,
            color_bin="solar",
        )


def test_add_gaussian_noise_reproducible_and_shape() -> None:
    noiseless_flux = np.ones(4)
    sigma = np.full(4, 0.01)

    noisy_1 = add_gaussian_noise(noiseless_flux, sigma, random_seed=42)
    noisy_2 = add_gaussian_noise(noiseless_flux, sigma, random_seed=42)

    assert noisy_1.shape == noiseless_flux.shape
    assert np.array_equal(noisy_1, noisy_2)


@pytest.mark.parametrize("bad_sigma", [0.0, -0.01])
def test_add_gaussian_noise_invalid_sigma_raises(bad_sigma: float) -> None:
    with pytest.raises(ValueError, match="positive"):
        add_gaussian_noise(
            noiseless_flux=np.ones(3),
            sigma_flux_fraction=np.array([0.01, bad_sigma, 0.01]),
            random_seed=1,
        )


def test_simulate_photsat_light_curve_expected_columns_and_reproducible() -> None:
    observations = _example_observations()

    light_curve_1 = simulate_photsat_light_curve(
        observations=observations,
        period_days=2.0,
        epoch_days=0.0,
        duration_days=0.25,
        depth_flux=0.01,
        magnitude=10.0,
        color_bin="solar",
        random_seed=42,
    )
    light_curve_2 = simulate_photsat_light_curve(
        observations=observations,
        period_days=2.0,
        epoch_days=0.0,
        duration_days=0.25,
        depth_flux=0.01,
        magnitude=10.0,
        color_bin="solar",
        random_seed=42,
    )

    expected_columns = {
        "timestamp",
        "time_day",
        "photsat_band",
        "in_event",
        "noiseless_flux",
        "sigma_flux_fraction",
        "noisy_flux",
        "flux_residual",
        "event_phase",
        "event_cycle",
        "angular_separation_deg",
        "fov_x_deg",
        "fov_y_deg",
    }
    assert expected_columns.issubset(light_curve_1.columns)
    assert len(light_curve_1) == len(observations)
    assert "in_event" in light_curve_1.columns
    assert np.array_equal(light_curve_1["noisy_flux"], light_curve_2["noisy_flux"])

    summary = summarize_synthetic_light_curve(light_curve_1)
    if summary["n_in_event_points"] > 0:
        assert summary["expected_event_snr"] > 0.0


def test_light_curve_boundary_band_not_silently_assigned() -> None:
    observations = _example_observations()
    observations.loc[0, "photsat_band"] = "BOUNDARY"

    with pytest.raises(ValueError, match="WIDE/RED"):
        simulate_photsat_light_curve(
            observations=observations,
            period_days=2.0,
            epoch_days=0.0,
            duration_days=0.25,
            depth_flux=0.01,
            magnitude=10.0,
            color_bin="solar",
            random_seed=42,
        )
