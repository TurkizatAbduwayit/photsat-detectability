"""Tests for generic coordinate utilities."""

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord

from photsat.coordinates import angular_separation_deg


def test_zero_separation():
    separation = angular_separation_deg(10.0, 20.0, 10.0, 20.0)
    assert np.isclose(separation, 0.0)


def test_quarter_circle_on_equator():
    separation = angular_separation_deg(0.0, 0.0, 90.0, 0.0)
    assert np.isclose(separation, 90.0)


def test_antipodal_points():
    separation = angular_separation_deg(0.0, 0.0, 180.0, 0.0)
    assert np.isclose(separation, 180.0)


def test_ra_wraparound():
    separation = angular_separation_deg(359.0, 0.0, 1.0, 0.0)
    assert np.isclose(separation, 2.0)


def test_vectorized_inputs():
    separations = angular_separation_deg(
        np.array([0.0, 0.0]),
        np.array([0.0, 0.0]),
        np.array([0.0, 90.0]),
        np.array([0.0, 0.0]),
    )

    expected = np.array([0.0, 90.0])
    assert np.allclose(separations, expected)


def test_against_astropy_skycoord():
    ra1, dec1 = 83.6331, 22.0145
    ra2, dec2 = 84.0, 22.5

    ours = angular_separation_deg(ra1, dec1, ra2, dec2)

    coord1 = SkyCoord(ra=ra1 * u.deg, dec=dec1 * u.deg)
    coord2 = SkyCoord(ra=ra2 * u.deg, dec=dec2 * u.deg)
    expected = coord1.separation(coord2).deg

    assert np.isclose(ours, expected)
