"""Tests for the active PhotSat square FoV model."""

import numpy as np
import pytest

from photsat.fov import (
    PhotSatFOV,
    is_within_photsat_fov,
    rotate_offsets_deg,
    sky_offsets_deg,
)


def test_sky_offsets_handles_ra_wraparound():
    x_offset, y_offset = sky_offsets_deg(
        target_ra_deg=359.9,
        target_dec_deg=0.0,
        pointing_ra_deg=0.1,
        pointing_dec_deg=0.0,
    )

    assert np.isclose(x_offset, -0.2, atol=1e-4)
    assert np.isclose(y_offset, 0.0, atol=1e-6)


def test_sky_offsets_vectorized_inputs():
    x_offset, y_offset = sky_offsets_deg(
        target_ra_deg=10.0,
        target_dec_deg=0.0,
        pointing_ra_deg=np.array([10.0, 9.0, 12.0]),
        pointing_dec_deg=np.array([0.0, 0.0, 0.0]),
    )

    assert np.allclose(x_offset, np.array([0.0, 1.0, -2.0]), atol=0.01)
    assert np.allclose(y_offset, np.array([0.0, 0.0, 0.0]), atol=1e-6)


def test_rotate_offsets_roll_90():
    x_rot, y_rot = rotate_offsets_deg(
        x_offset_deg=1.0,
        y_offset_deg=0.0,
        roll_angle_deg=90.0,
    )

    assert np.isclose(x_rot, 0.0, atol=1e-12)
    assert np.isclose(y_rot, -1.0, atol=1e-12)


def test_photsat_fov_accepts_square_footprint():
    mask = is_within_photsat_fov(
        target_ra_deg=0.5,
        target_dec_deg=0.5,
        pointing_ra_deg=np.array([0.0, 356.7, 356.4]),
        pointing_dec_deg=np.array([0.0, 0.0, 0.0]),
    )

    expected = np.array([True, True, False])
    assert np.array_equal(mask, expected)


def test_photsat_fov_assigns_checkerboard_bands():
    model = PhotSatFOV()
    band = model.band_from_detector_offsets(
        fov_x_deg=np.array([-1.0, 1.0, -1.0, 1.0]),
        fov_y_deg=np.array([1.0, 1.0, -1.0, -1.0]),
    )

    expected = np.array(["WIDE", "RED", "RED", "WIDE"])
    assert np.array_equal(band, expected)


def test_photsat_fov_can_select_single_band():
    model = PhotSatFOV(valid_bands=("WIDE",))
    evaluation = model.evaluate(
        target_ra_deg=10.0,
        target_dec_deg=1.0,
        pointing_ra_deg=np.array([11.0, 9.0]),
        pointing_dec_deg=np.array([0.0, 0.0]),
    )

    assert np.array_equal(evaluation["photsat_band"], np.array(["WIDE", "RED"]))
    assert np.array_equal(evaluation["in_fov"], np.array([True, False]))


def test_roll_angle_affects_single_band_selection():
    no_roll = PhotSatFOV(valid_bands=("WIDE",), roll_angle_deg=0.0)
    roll_90 = PhotSatFOV(valid_bands=("WIDE",), roll_angle_deg=90.0)

    no_roll_selected = no_roll.contains(
        target_ra_deg=3.0,
        target_dec_deg=1.0,
        pointing_ra_deg=0.0,
        pointing_dec_deg=0.0,
    )
    roll_90_selected = roll_90.contains(
        target_ra_deg=3.0,
        target_dec_deg=1.0,
        pointing_ra_deg=0.0,
        pointing_dec_deg=0.0,
    )

    assert no_roll_selected is False
    assert roll_90_selected is True


def test_default_boundary_policy_excludes_sector_boundaries():
    evaluation = PhotSatFOV().evaluate(
        target_ra_deg=10.0,
        target_dec_deg=0.0,
        pointing_ra_deg=10.0,
        pointing_dec_deg=0.0,
    )

    assert evaluation["photsat_band"] == "BOUNDARY"
    assert evaluation["is_sector_boundary"] is True
    assert evaluation["boundary_policy"] == "exclude"
    assert evaluation["in_fov"] is False


def test_assign_boundary_policy_keeps_historical_deterministic_assignment():
    evaluation = PhotSatFOV(boundary_policy="assign").evaluate(
        target_ra_deg=10.0,
        target_dec_deg=0.0,
        pointing_ra_deg=10.0,
        pointing_dec_deg=0.0,
    )

    assert evaluation["photsat_band"] == "RED"
    assert evaluation["is_sector_boundary"] is True
    assert evaluation["in_fov"] is True


def test_boundary_policy_keeps_boundary_in_full_fov_selection():
    evaluation = PhotSatFOV(boundary_policy="boundary").evaluate(
        target_ra_deg=10.0,
        target_dec_deg=0.0,
        pointing_ra_deg=10.0,
        pointing_dec_deg=0.0,
    )

    assert evaluation["photsat_band"] == "BOUNDARY"
    assert evaluation["is_sector_boundary"] is True
    assert evaluation["in_fov"] is True


def test_boundary_policy_excludes_boundary_from_single_band_selection():
    evaluation = PhotSatFOV(
        valid_bands=("WIDE",),
        boundary_policy="boundary",
    ).evaluate(
        target_ra_deg=10.0,
        target_dec_deg=0.0,
        pointing_ra_deg=10.0,
        pointing_dec_deg=0.0,
    )

    assert evaluation["photsat_band"] == "BOUNDARY"
    assert evaluation["in_fov"] is False


def test_footprint_vertices_are_closed():
    vertices = PhotSatFOV().footprint_vertices_deg()

    assert vertices.shape == (5, 2)
    assert np.allclose(vertices[0], vertices[-1])


def test_invalid_photsat_band_raises_error():
    with pytest.raises(ValueError, match="Unsupported PhotSat band"):
        PhotSatFOV(valid_bands=("WIDE", "OUT"))


def test_invalid_boundary_policy_raises_error():
    with pytest.raises(ValueError, match="boundary_policy"):
        PhotSatFOV(boundary_policy="unknown")


def test_invalid_geometry_parameters_raise_error():
    with pytest.raises(ValueError, match="full_width_deg"):
        PhotSatFOV(full_width_deg=np.nan)

    with pytest.raises(ValueError, match="roll_angle_deg"):
        PhotSatFOV(roll_angle_deg=np.inf)
