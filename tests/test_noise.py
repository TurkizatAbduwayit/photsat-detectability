"""Tests for PhotSat photometric-noise utilities."""

import numpy as np
import pytest

from photsat.noise import (
    MAG_TO_FLUX_FACTOR,
    effective_sigma_flux_fraction,
    estimate_depth_threshold_from_flux_uncertainties,
    estimate_detectability_threshold,
    event_snr,
    event_snr_from_flux_uncertainties,
    mag_uncertainty_to_flux_fraction,
    photometric_sigma_flux_fraction_for_bands,
    photometric_sigma_mag,
    photometric_sigma_mag_1s,
    photometric_sigma_mag_for_bands,
    scale_sigma_mag,
    select_noise_coefficient,
    single_point_snr,
    transit_depth_from_radius_ratio,
)


def test_select_noise_coefficient_accepts_vis1_alias():
    wide = select_noise_coefficient(filter_name="WIDE", color_bin="solar")
    vis1 = select_noise_coefficient(filter_name="VIS1", color_bin="solar")

    assert vis1 == wide


def test_wide_solar_sigma_mag_1s_uses_table6_log10_relation():
    sigma = photometric_sigma_mag_1s(
        magnitude=10.0,
        filter_name="WIDE",
        color_bin="solar",
    )

    assert np.isclose(sigma, 10.0 ** (-5.07 + 0.40 * 10.0))


def test_general_photsat_relation_uses_natural_log_coefficients():
    sigma = photometric_sigma_mag_1s(
        magnitude=10.0,
        filter_name="PHOTSAT",
        color_bin="all",
        relation="photsat_mag",
    )

    assert np.isclose(sigma, np.exp(-11.70 + 0.92 * 10.0))


def test_sigma_scaling_with_exposure_time_and_coadds():
    assert np.isclose(
        scale_sigma_mag(sigma_mag_1s=0.1, exposure_time_s=2.0, n_obs=50),
        0.1 / np.sqrt(100.0),
    )


def test_photometric_sigma_mag_combines_relation_and_scaling():
    sigma = photometric_sigma_mag(
        magnitude=10.0,
        filter_name="WIDE",
        color_bin="solar",
        exposure_time_s=1.0,
        n_obs=50,
    )
    expected = 10.0 ** (-5.07 + 0.40 * 10.0) / np.sqrt(50.0)

    assert np.isclose(sigma, expected)


def test_mag_uncertainty_to_flux_fraction():
    assert np.isclose(
        mag_uncertainty_to_flux_fraction(0.001),
        0.001 / MAG_TO_FLUX_FACTOR,
    )


def test_transit_depth_from_radius_ratio():
    assert np.isclose(transit_depth_from_radius_ratio(0.1), 0.01)


def test_single_point_and_event_snr():
    assert np.isclose(
        single_point_snr(depth_flux=0.01, sigma_flux_fraction=0.001),
        10.0,
    )
    assert np.isclose(
        event_snr(
            depth_flux=0.01,
            sigma_flux_fraction=0.001,
            n_in_event_points=4,
        ),
        20.0,
    )


def test_estimate_detectability_threshold():
    threshold = estimate_detectability_threshold(
        sigma_flux_fraction=0.001,
        n_in_event_points=4,
        snr_threshold=10.0,
    )

    assert np.isclose(threshold, 0.005)


def test_vectorized_inputs_are_supported():
    magnitudes = np.array([8.0, 10.0, 12.0])
    sigma = photometric_sigma_mag_1s(magnitudes, filter_name="WIDE", color_bin="solar")

    assert isinstance(sigma, np.ndarray)
    assert sigma.shape == magnitudes.shape
    assert np.all(np.diff(sigma) > 0.0)


def test_scalar_depth_and_vector_noise_returns_vector_snr():
    sigma_flux = np.array([0.001, 0.002])
    snr = single_point_snr(depth_flux=0.01, sigma_flux_fraction=sigma_flux)

    assert isinstance(snr, np.ndarray)
    assert np.allclose(snr, [10.0, 5.0])


def test_invalid_physical_inputs_raise_errors():
    with pytest.raises(ValueError, match="exposure_time_s"):
        scale_sigma_mag(0.1, exposure_time_s=0.0)

    with pytest.raises(ValueError, match="sigma_flux_fraction"):
        single_point_snr(depth_flux=0.01, sigma_flux_fraction=0.0)

    with pytest.raises(ValueError, match="radius_ratio"):
        transit_depth_from_radius_ratio(-0.1)


def test_photometric_sigma_mag_for_bands_matches_individual_filters():
    bands = np.array(["WIDE", "RED"])
    sigma = photometric_sigma_mag_for_bands(
        magnitude=10.0,
        bands=bands,
        color_bin="solar",
        exposure_time_s=1.0,
        n_obs=50,
    )

    expected_wide = photometric_sigma_mag(
        magnitude=10.0,
        filter_name="WIDE",
        color_bin="solar",
        exposure_time_s=1.0,
        n_obs=50,
    )
    expected_red = photometric_sigma_mag(
        magnitude=10.0,
        filter_name="RED",
        color_bin="solar",
        exposure_time_s=1.0,
        n_obs=50,
    )

    assert np.allclose(sigma, np.array([expected_wide, expected_red]))


def test_photometric_sigma_flux_fraction_for_bands_is_positive():
    sigma_flux = photometric_sigma_flux_fraction_for_bands(
        magnitude=10.0,
        bands=np.array(["WIDE", "RED", "WIDE"]),
        color_bin="solar",
        exposure_time_s=1.0,
        n_obs=50,
    )

    assert isinstance(sigma_flux, np.ndarray)
    assert sigma_flux.shape == (3,)
    assert np.all(sigma_flux > 0.0)


def test_band_aware_event_snr_matches_equal_error_case():
    depth_flux = 0.01
    sigma_flux = np.array([0.001, 0.001, 0.001, 0.001])

    old_snr = event_snr(
        depth_flux=depth_flux,
        sigma_flux_fraction=0.001,
        n_in_event_points=4,
    )
    new_snr = event_snr_from_flux_uncertainties(
        depth_flux=depth_flux,
        sigma_flux_fraction=sigma_flux,
    )

    assert np.isclose(new_snr, old_snr)


def test_effective_sigma_flux_fraction_uses_inverse_variance_sum():
    sigma_flux = np.array([0.001, 0.002])
    effective = effective_sigma_flux_fraction(sigma_flux)

    expected = 1.0 / np.sqrt((1.0 / 0.001**2) + (1.0 / 0.002**2))
    assert np.isclose(effective, expected)


def test_depth_threshold_from_flux_uncertainties():
    sigma_flux = np.array([0.001, 0.001, 0.001, 0.001])

    threshold = estimate_depth_threshold_from_flux_uncertainties(
        sigma_flux_fraction=sigma_flux,
        snr_threshold=10.0,
    )

    assert np.isclose(threshold, 0.005)


def test_photometric_sigma_mag_for_bands_rejects_outside_band():
    with pytest.raises(ValueError, match="Unsupported band"):
        photometric_sigma_mag_for_bands(
            magnitude=10.0,
            bands=np.array(["WIDE", "OUT"]),
            color_bin="solar",
        )
