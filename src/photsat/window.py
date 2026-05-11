"""Observation-window utilities for PhotSat pointing data."""

from __future__ import annotations

import pandas as pd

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
    fov_model: object | None = None,
) -> pd.DataFrame:
    """Return PhotSat pointing rows where a target is inside the selected FoV.

    Parameters
    ----------
    target_ra_deg, target_dec_deg
        Target-star right ascension and declination in degrees.
    pointing
        Normalized PhotSat pointing dataframe. It must contain at least the
        columns ``timestamp``, ``ra_deg``, and ``dec_deg``.
    fov_radius_deg
        Radius of the circular field-of-view approximation in degrees. This is
        used only when ``fov_model`` is not provided. Keeping this parameter
        preserves the original Module 1-6 API.
    fov_model
        Optional FoV model object with an ``evaluate(...)`` method, such as
        ``photsat.fov.PhotSatFOV``. If omitted, the function uses the legacy
        circular FoV approximation.

    Returns
    -------
    pandas.DataFrame
        Subset of the pointing dataframe for which the target is inside the
        selected FoV. The returned dataframe always includes:

        - ``pointing_index``
        - ``target_ra_deg``
        - ``target_dec_deg``
        - ``angular_separation_deg``
        - ``target_offset_x_deg``
        - ``target_offset_y_deg``
        - ``fov_x_deg``
        - ``fov_y_deg``
        - ``in_fov``
        - ``fov_model_name``

        PhotSat-specific models may add additional diagnostics such as
        ``photsat_band``.

    Notes
    -----
    The default call remains backward compatible with the previous circular
    FoV implementation. Passing ``fov_model`` enables the newer square PhotSat
    detector-footprint model without changing downstream Module 5/6 functions.
    """
    from photsat.fov import CircularFOV

    target_ra_deg = float(target_ra_deg)
    target_dec_deg = float(target_dec_deg)

    _validate_target_coordinates(target_ra_deg, target_dec_deg)
    _validate_pointing_dataframe(pointing)

    if fov_model is None:
        fov_radius_deg = float(fov_radius_deg)
        if fov_radius_deg < 0.0:
            raise ValueError("fov_radius_deg must be non-negative.")
        fov_model = CircularFOV(radius_deg=fov_radius_deg)
    elif not hasattr(fov_model, "evaluate"):
        raise TypeError("fov_model must provide an evaluate(...) method.")

    evaluation = fov_model.evaluate(
        target_ra_deg=target_ra_deg,
        target_dec_deg=target_dec_deg,
        pointing_ra_deg=pointing["ra_deg"].to_numpy(dtype=float),
        pointing_dec_deg=pointing["dec_deg"].to_numpy(dtype=float),
    )

    mask = pd.Series(evaluation["in_fov"], index=pointing.index, dtype=bool)

    observations = pointing.loc[mask].copy()
    observations["pointing_index"] = observations.index
    observations["target_ra_deg"] = target_ra_deg
    observations["target_dec_deg"] = target_dec_deg

    diagnostic_columns = (
        "angular_separation_deg",
        "target_offset_x_deg",
        "target_offset_y_deg",
        "fov_x_deg",
        "fov_y_deg",
        "in_fov",
        "photsat_band",
    )
    for column in diagnostic_columns:
        if column in evaluation:
            values = evaluation[column]
            if isinstance(values, str):
                observations[column] = values
            else:
                observations[column] = pd.Series(values, index=pointing.index).loc[mask]

    observations["fov_model_name"] = evaluation.get(
        "fov_model_name",
        getattr(fov_model, "name", type(fov_model).__name__),
    )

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
        unique observing days, time gaps, angular-separation range, and optional
        FoV/band diagnostics when those columns are available.
    """
    if "timestamp" not in observations.columns:
        raise ValueError("observations must contain a 'timestamp' column.")

    empty_summary = {
        "n_observations": 0,
        "start_time": None,
        "end_time": None,
        "n_unique_days": 0,
        "median_gap_days": None,
        "min_gap_days": None,
        "max_gap_days": None,
        "min_angular_separation_deg": None,
        "max_angular_separation_deg": None,
        "fov_model_names": None,
        "n_wide_observations": 0,
        "n_red_observations": 0,
        "n_photsat_band_observations": 0,
        "max_abs_fov_x_deg": None,
        "max_abs_fov_y_deg": None,
    }

    if len(observations) == 0:
        return empty_summary

    result = add_time_gaps(observations)
    gaps = result["gap_since_previous_days"].dropna()

    if "angular_separation_deg" in result.columns:
        min_sep = float(result["angular_separation_deg"].min())
        max_sep = float(result["angular_separation_deg"].max())
    else:
        min_sep = None
        max_sep = None

    if "fov_model_name" in result.columns:
        fov_model_names = sorted(
            result["fov_model_name"].dropna().astype(str).unique().tolist()
        )
        fov_model_names_text = ",".join(fov_model_names) if fov_model_names else None
    else:
        fov_model_names_text = None

    if "photsat_band" in result.columns:
        band_counts = result["photsat_band"].dropna().astype(str).value_counts()
        n_wide = int(band_counts.get("WIDE", 0))
        n_red = int(band_counts.get("RED", 0))
        n_band = int(n_wide + n_red)
    else:
        n_wide = 0
        n_red = 0
        n_band = 0

    if "fov_x_deg" in result.columns:
        max_abs_fov_x = float(result["fov_x_deg"].abs().max())
    else:
        max_abs_fov_x = None

    if "fov_y_deg" in result.columns:
        max_abs_fov_y = float(result["fov_y_deg"].abs().max())
    else:
        max_abs_fov_y = None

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
        "fov_model_names": fov_model_names_text,
        "n_wide_observations": n_wide,
        "n_red_observations": n_red,
        "n_photsat_band_observations": n_band,
        "max_abs_fov_x_deg": max_abs_fov_x,
        "max_abs_fov_y_deg": max_abs_fov_y,
    }
