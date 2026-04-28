"""Coordinate and field-of-view utilities for PhotSat calculations.

This module contains geometry functions that are independent of any specific
PhotSat input file format. They are used to decide whether a target at a given
RA/Dec lies inside the satellite field of view for a given pointing center.
"""

from __future__ import annotations

import numpy as np


def angular_separation_deg(
    ra1_deg: float | np.ndarray,
    dec1_deg: float | np.ndarray,
    ra2_deg: float | np.ndarray,
    dec2_deg: float | np.ndarray,
) -> float | np.ndarray:
    """Return the great-circle angular separation between two sky positions.

    Parameters
    ----------
    ra1_deg, dec1_deg
        Right ascension and declination of the first position in degrees.
    ra2_deg, dec2_deg
        Right ascension and declination of the second position in degrees.

    Returns
    -------
    float or numpy.ndarray
        Angular separation in degrees.

    Notes
    -----
    The sky is a sphere, so RA/Dec positions must be compared using spherical
    geometry rather than Euclidean distance in the RA-Dec plane.

    This implementation uses the haversine formula, which is numerically stable
    for both small and large angular separations. Scalar and numpy array inputs
    are both supported.
    """
    ra1 = np.deg2rad(ra1_deg)
    dec1 = np.deg2rad(dec1_deg)
    ra2 = np.deg2rad(ra2_deg)
    dec2 = np.deg2rad(dec2_deg)

    delta_ra = ra2 - ra1
    delta_dec = dec2 - dec1

    haversine = (
        np.sin(delta_dec / 2.0) ** 2
        + np.cos(dec1) * np.cos(dec2) * np.sin(delta_ra / 2.0) ** 2
    )

    haversine = np.clip(haversine, 0.0, 1.0)
    separation_rad = 2.0 * np.arcsin(np.sqrt(haversine))
    separation_deg = np.rad2deg(separation_rad)

    if np.ndim(separation_deg) == 0:
        return float(separation_deg)

    return separation_deg


def is_within_circular_fov(
    target_ra_deg: float,
    target_dec_deg: float,
    pointing_ra_deg: float | np.ndarray,
    pointing_dec_deg: float | np.ndarray,
    fov_radius_deg: float,
) -> bool | np.ndarray:
    """Return whether a target lies within a circular field-of-view approximation.

    Parameters
    ----------
    target_ra_deg, target_dec_deg
        Target-star right ascension and declination in degrees.
    pointing_ra_deg, pointing_dec_deg
        PhotSat pointing-center right ascension and declination in degrees.
        These may be scalars or numpy arrays.
    fov_radius_deg
        Radius of the circular field-of-view approximation in degrees.

    Returns
    -------
    bool or numpy.ndarray
        True where the target is inside or on the field-of-view radius.

    Notes
    -----
    This is a first-order approximation. If the PhotSat field of view is treated
    as an 8 deg x 8 deg square, a later module can replace this circular mask
    with a projected square-footprint test.
    """
    if fov_radius_deg < 0:
        raise ValueError("fov_radius_deg must be non-negative.")

    separation_deg = angular_separation_deg(
        target_ra_deg,
        target_dec_deg,
        pointing_ra_deg,
        pointing_dec_deg,
    )

    mask = separation_deg <= fov_radius_deg

    if np.ndim(mask) == 0:
        return bool(mask)

    return mask
