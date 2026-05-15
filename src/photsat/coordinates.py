"""Generic spherical-coordinate utilities for PhotSat calculations. 
PS: The modified coordinate module does not contain the FOV function; 
it only performs angular separation calculations. 
To determine whether the result is within the FOV, 
we created a separate FOV function model later."""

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
    """
    ra1 = np.deg2rad(ra1_deg)
    dec1 = np.deg2rad(dec1_deg)
    ra2 = np.deg2rad(ra2_deg)
    dec2 = np.deg2rad(dec2_deg)

    delta_ra = ra2 - ra1
    delta_dec = dec2 - dec1

    """here we use the haversine formula for numerical stability, especially for small angles"""

    haversine = (
        np.sin(delta_dec / 2.0) ** 2
        + np.cos(dec1) * np.cos(dec2) * np.sin(delta_ra / 2.0) ** 2
    )

    """clip haversine to [0, 1] to avoid numerical issues with arcsin outside its domain"""

    haversine = np.clip(haversine, 0.0, 1.0)
    separation_rad = 2.0 * np.arcsin(np.sqrt(haversine))
    separation_deg = np.rad2deg(separation_rad)

    if np.ndim(separation_deg) == 0:
        return float(separation_deg)

    return separation_deg
