"""Tests for generic coordinate utilities."""

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord

from photsat.coordinates import angular_separation_deg

"""For the same coordinate point, the separation should be 0."""
def test_zero_separation():
    separation = angular_separation_deg(10.0, 20.0, 10.0, 20.0)
    assert np.isclose(separation, 0.0)

"""At the equator, the difference in RA is 90 deg, 
so the separation should also be 90 deg."""
def test_quarter_circle_on_equator():
    separation = angular_separation_deg(0.0, 0.0, 90.0, 0.0)
    assert np.isclose(separation, 90.0)

"""The antipodal separation should be 180 degrees."""
def test_antipodal_points():
    separation = angular_separation_deg(0.0, 0.0, 180.0, 0.0)
    assert np.isclose(separation, 180.0)

"""The distance from RA 359 to RA 1 should be 2 deg."""
def test_ra_wraparound():
    separation = angular_separation_deg(359.0, 0.0, 1.0, 0.0)
    assert np.isclose(separation, 2.0)

"""NumPy array input should return an array normally."""
def test_vectorized_inputs():
    separations = angular_separation_deg(
        np.array([0.0, 0.0]),
        np.array([0.0, 0.0]),
        np.array([0.0, 90.0]),
        np.array([0.0, 0.0]),
    )

    expected = np.array([0.0, 90.0])
    assert np.allclose(separations, expected)

"""This test is particularly important because Astropy is the 
standard library for astronomical coordinate calculations. 
The fact that the project's own functions align with Astropy 
demonstrates that the basic spherical distance calculations are 
reliable."""
def test_against_astropy_skycoord():
    ra1, dec1 = 83.6331, 22.0145
    ra2, dec2 = 84.0, 22.5

    ours = angular_separation_deg(ra1, dec1, ra2, dec2)

    coord1 = SkyCoord(ra=ra1 * u.deg, dec=dec1 * u.deg)
    coord2 = SkyCoord(ra=ra2 * u.deg, dec=dec2 * u.deg)
    expected = coord1.separation(coord2).deg

    assert np.isclose(ours, expected)
