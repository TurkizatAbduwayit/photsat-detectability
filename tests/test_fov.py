"""Tests for PhotSat field-of-view geometry models."""

import numpy as np

from photsat.coordinates import is_within_circular_fov as old_circular_mask
from photsat.fov import (
    CircularFOV,
    PhotSatFOV,
    RectangularFOV,
    is_within_photsat_fov,
    is_within_rectangular_fov,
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


def test_circular_fov_matches_legacy_mask():
    pointing_ra = np.array([10.0, 12.0, 20.0])
    pointing_dec = np.array([0.0, 0.0, 0.0])

    new_mask = CircularFOV(radius_deg=4.0).contains(
        target_ra_deg=10.0,
        target_dec_deg=0.0,
        pointing_ra_deg=pointing_ra,
        pointing_dec_deg=pointing_dec,
    )
    old_mask = old_circular_mask(
        target_ra_deg=10.0,
        target_dec_deg=0.0,
        pointing_ra_deg=pointing_ra,
        pointing_dec_deg=pointing_dec,
        fov_radius_deg=4.0,
    )

    assert np.array_equal(new_mask, old_mask)


def test_rectangular_fov_inside_edge_and_outside():
    mask = is_within_rectangular_fov(
        target_ra_deg=0.0,
        target_dec_deg=0.0,
        pointing_ra_deg=np.array([0.0, -4.0, -4.1, 0.0]),
        pointing_dec_deg=np.array([0.0, 0.0, 0.0, -4.1]),
        width_deg=8.0,
        height_deg=8.0,
        roll_angle_deg=0.0,
    )

    expected = np.array([True, True, False, False])
    assert np.array_equal(mask, expected)


def test_rectangular_fov_roll_angle_changes_containment():
    model_no_roll = RectangularFOV(width_deg=8.0, height_deg=2.0, roll_angle_deg=0.0)
    model_roll_90 = RectangularFOV(width_deg=8.0, height_deg=2.0, roll_angle_deg=90.0)

    # Target is 3 deg north of the pointing. It is outside a short unrotated
    # rectangle but inside after the long detector axis is rolled north-south.
    no_roll = model_no_roll.contains(
        target_ra_deg=0.0,
        target_dec_deg=3.0,
        pointing_ra_deg=0.0,
        pointing_dec_deg=0.0,
    )
    roll_90 = model_roll_90.contains(
        target_ra_deg=0.0,
        target_dec_deg=3.0,
        pointing_ra_deg=0.0,
        pointing_dec_deg=0.0,
    )

    assert no_roll is False
    assert roll_90 is True


def test_photsat_fov_accepts_square_footprint():
    mask = is_within_photsat_fov(
        target_ra_deg=0.0,
        target_dec_deg=0.0,
        pointing_ra_deg=np.array([0.0, -3.9, -4.1]),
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
        target_ra_deg=0.0,
        target_dec_deg=0.0,
        pointing_ra_deg=np.array([1.0, -1.0]),
        pointing_dec_deg=np.array([-1.0, -1.0]),
    )

    # Relative to the two pointings, the target lies in top-left WIDE and
    # top-right RED respectively.
    assert np.array_equal(evaluation["photsat_band"], np.array(["WIDE", "RED"]))
    assert np.array_equal(evaluation["in_fov"], np.array([True, False]))
