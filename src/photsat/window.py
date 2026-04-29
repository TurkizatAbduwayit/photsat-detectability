"""Observation-window utilities for PhotSat pointing data."""

from __future__ import annotations

import pandas as pd

from photsat.coordinates import angular_separation_deg

POINTING_REQUIRED_COLUMNS = ("timestamp", "ra_deg", "dec_deg")


def _validate_target_coordinates(target_ra_deg: float, target_dec_deg: float) -> None:
    """Validate scalar target coordinates."""
    if not 0.0 <= target_ra_deg < 360.0:
        raise ValueError("target_ra_deg must satisfy 0 <= RA < 360 degrees.")

    if not -90.0 <= target_dec_deg <= 90.0:
        raise ValueError("target_dec_deg must satisfy -90 <= Dec <= 90 degrees.")


def _validate_pointing_dataframe(pointing: pd.DataFrame) -> None:
    """Validate that a pointing dataframe contains the required columns."""
    missing_columns = [
        column for column in POINTING_REQUIRED_COLUMNS if column not in pointing.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing required pointing columns: {missing_columns}")


def get_observation_times(
    target_ra_deg: float,
    target_dec_deg: float,
    pointing: pd.DataFrame,
    fov_radius_deg: float = 4.0,
) -> pd.DataFrame:
    """Return PhotSat pointing rows where a target is inside the circular FoV.

    Parameters
    ----------
    target_ra_deg, target_dec_deg
        Target-star right ascension and declination in degrees.
    pointing
        Normalized PhotSat pointing dataframe. It must contain at least the
        columns ``timestamp``, ``ra_deg``, and ``dec_deg``.
    fov_radius_deg
        Radius of the circular field-of-view approximation in degrees.

    Returns
    -------
    pandas.DataFrame
        Subset of the pointing dataframe for which the target is inside the
        circular FoV approximation. The returned dataframe includes three
        additional columns:

        - ``target_ra_deg``
        - ``target_dec_deg``
        - ``angular_separation_deg``

    Notes
    -----
    This is the first operational version of the PhotSat observation-window
    function. It uses a circular FoV approximation. Later, this can be replaced
    or complemented by a square field-of-view or detector-footprint model.
    """
    target_ra_deg = float(target_ra_deg)
    target_dec_deg = float(target_dec_deg)
    fov_radius_deg = float(fov_radius_deg)

    _validate_target_coordinates(target_ra_deg, target_dec_deg)
    _validate_pointing_dataframe(pointing)

    if fov_radius_deg < 0.0:
        raise ValueError("fov_radius_deg must be non-negative.")

    separations = angular_separation_deg(
        target_ra_deg,
        target_dec_deg,
        pointing["ra_deg"].to_numpy(dtype=float),
        pointing["dec_deg"].to_numpy(dtype=float),
    )

    mask = separations <= fov_radius_deg

    observations = pointing.loc[mask].copy()
    observations["target_ra_deg"] = target_ra_deg
    observations["target_dec_deg"] = target_dec_deg
    observations["angular_separation_deg"] = separations[mask]

    observations["timestamp"] = pd.to_datetime(
        observations["timestamp"], errors="coerce"
    )

    if observations["timestamp"].isna().any():
        raise ValueError("Observation timestamps contain invalid values.")

    observations = observations.sort_values("timestamp").reset_index(drop=True)

    return observations


def add_time_gaps(observations: pd.DataFrame) -> pd.DataFrame:
    """Add the time gap since the previous observation in days.

    Parameters
    ----------
    observations
        Observation-window dataframe returned by ``get_observation_times``.

    Returns
    -------
    pandas.DataFrame
        Copy of the input dataframe with an additional column:
        ``gap_since_previous_days``.
    """
    if "timestamp" not in observations.columns:
        raise ValueError("observations must contain a 'timestamp' column.")

    result = observations.copy()
    result["timestamp"] = pd.to_datetime(result["timestamp"], errors="coerce")

    if result["timestamp"].isna().any():
        raise ValueError("Observation timestamps contain invalid values.")

    result = result.sort_values("timestamp").reset_index(drop=True)
    result["gap_since_previous_days"] = (
        result["timestamp"].diff().dt.total_seconds() / 86400.0
    )

    return result


def summarize_observation_window(observations: pd.DataFrame) -> dict[str, object]:
    """Return a compact summary of an observation-window dataframe.

    Parameters
    ----------
    observations
        Observation-window dataframe returned by ``get_observation_times``.

    Returns
    -------
    dict
        Summary statistics including number of observations, time range,
        unique observing days, time gaps, and angular-separation range.
    """
    if "timestamp" not in observations.columns:
        raise ValueError("observations must contain a 'timestamp' column.")

    if len(observations) == 0:
        return {
            "n_observations": 0,
            "start_time": None,
            "end_time": None,
            "n_unique_days": 0,
            "median_gap_days": None,
            "min_gap_days": None,
            "max_gap_days": None,
            "min_angular_separation_deg": None,
            "max_angular_separation_deg": None,
        }

    result = add_time_gaps(observations)
    gaps = result["gap_since_previous_days"].dropna()

    if "angular_separation_deg" in result.columns:
        min_sep = float(result["angular_separation_deg"].min())
        max_sep = float(result["angular_separation_deg"].max())
    else:
        min_sep = None
        max_sep = None

    return {
        "n_observations": len(result),
        "start_time": result["timestamp"].min(),
        "end_time": result["timestamp"].max(),
        "n_unique_days": int(result["timestamp"].dt.date.nunique()),
        "median_gap_days": float(gaps.median()) if not gaps.empty else None,
        "min_gap_days": float(gaps.min()) if not gaps.empty else None,
        "max_gap_days": float(gaps.max()) if not gaps.empty else None,
        "min_angular_separation_deg": min_sep,
        "max_angular_separation_deg": max_sep,
    }
