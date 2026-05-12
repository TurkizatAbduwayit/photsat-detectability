"""Synthetic PhotSat light-curve injection utilities.

This module builds noisy box-event light curves on an already-computed
PhotSat observation window. It intentionally does not handle FoV geometry,
pointing-file I/O, period recovery, or catalogue ingestion.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from photsat.events import (
    periodic_event_sampling_table,
    validate_periodic_event_parameters,
)
from photsat.noise import (
    PHOTSAT_ONBOARD_COADD_NOBS,
    effective_sigma_flux_fraction as combine_sigma_flux_fraction,
    event_snr_from_flux_uncertainties,
    photometric_sigma_flux_fraction_for_bands,
)

PHOTSAT_LIGHTCURVE_BANDS = ("WIDE", "RED")


def _as_1d_float_array(values: Sequence[float] | np.ndarray, name: str) -> np.ndarray:
    """Return values as a finite one-dimensional float array."""
    array = np.asarray(values, dtype=float)

    if array.ndim == 0:
        array = array.reshape(1)

    if array.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional array.")

    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values.")

    return array


def _validate_depth_flux(depth_flux: float) -> float:
    """Validate and return a physical fractional flux depth."""
    depth_flux = float(depth_flux)

    if not np.isfinite(depth_flux):
        raise ValueError("depth_flux must be finite.")

    if depth_flux < 0.0 or depth_flux > 1.0:
        raise ValueError("depth_flux must satisfy 0 <= depth_flux <= 1.")

    return depth_flux


def _normalize_bands(bands: Sequence[str] | np.ndarray) -> np.ndarray:
    """Return normalized PhotSat band labels."""
    band_array = np.asarray(bands, dtype=object)

    if band_array.ndim != 1:
        raise ValueError("PhotSat band labels must be one-dimensional.")

    if pd.isna(band_array).any():
        raise ValueError("PhotSat band labels must not contain missing values.")

    return np.asarray([str(band).strip().upper() for band in band_array], dtype=object)


def _validate_science_bands(bands: Sequence[str] | np.ndarray) -> np.ndarray:
    """Validate that all labels are active WIDE/RED science bands."""
    normalized_bands = _normalize_bands(bands)
    allowed = set(PHOTSAT_LIGHTCURVE_BANDS)
    invalid = sorted(set(normalized_bands) - allowed)

    if invalid:
        raise ValueError(
            "Module 7 synthetic light curves only accept WIDE/RED science bands; "
            f"found invalid label(s): {invalid}."
        )

    return normalized_bands


def _time_days_from_observations(
    observations: pd.DataFrame,
    time_zero: str | pd.Timestamp | None = None,
) -> np.ndarray:
    """Return observation times in days relative to a reference timestamp."""
    if "timestamp" not in observations.columns:
        raise ValueError("observations must contain a 'timestamp' column.")

    timestamps = pd.to_datetime(observations["timestamp"], errors="coerce")

    if timestamps.isna().any():
        raise ValueError("observations contain invalid timestamps.")

    if time_zero is None:
        reference_time = timestamps.min().normalize()
    else:
        reference_time = pd.Timestamp(time_zero)

    return ((timestamps - reference_time).dt.total_seconds() / 86400.0).to_numpy(
        dtype=float
    )


def box_event_flux_model(
    time_days: Sequence[float] | np.ndarray,
    period_days: float,
    epoch_days: float,
    duration_days: float,
    depth_flux: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return a box-shaped periodic event model.

    Out-of-event flux is 1.0. In-event flux is ``1.0 - depth_flux``.
    """
    time_days = _as_1d_float_array(time_days, "time_days")
    validate_periodic_event_parameters(
        period_days=period_days, duration_days=duration_days
    )
    epoch_days = float(epoch_days)
    depth_flux = _validate_depth_flux(depth_flux)

    if not np.isfinite(epoch_days):
        raise ValueError("epoch_days must be finite.")

    sampling_table = periodic_event_sampling_table(
        time_days=time_days,
        period_days=period_days,
        epoch_days=epoch_days,
        duration_days=duration_days,
    )
    in_event = sampling_table["in_event"].to_numpy(dtype=bool)
    noiseless_flux = np.ones(time_days.shape, dtype=float)
    noiseless_flux[in_event] = 1.0 - depth_flux

    return noiseless_flux, in_event


def sigma_flux_for_observations(
    observations: pd.DataFrame,
    magnitude: float,
    color_bin: str,
    band_column: str = "photsat_band",
    relation: str = "gaia_g",
    exposure_time_s: float = 1.0,
    n_obs: int | float = PHOTSAT_ONBOARD_COADD_NOBS,
) -> np.ndarray:
    """Return per-observation fractional-flux uncertainties.

    Only WIDE and RED science-band labels are accepted. Boundary, OUT, missing,
    or otherwise unsupported labels raise ``ValueError`` instead of being
    silently assigned a noise model.
    """
    if band_column not in observations.columns:
        raise ValueError(f"observations must contain a {band_column!r} column.")

    bands = _validate_science_bands(observations[band_column].to_numpy())
    sigma_flux = photometric_sigma_flux_fraction_for_bands(
        magnitude=float(magnitude),
        bands=bands,
        color_bin=color_bin,
        relation=relation,
        exposure_time_s=exposure_time_s,
        n_obs=n_obs,
    )

    sigma_flux = np.asarray(sigma_flux, dtype=float)

    if sigma_flux.shape != bands.shape:
        sigma_flux = np.broadcast_to(sigma_flux, bands.shape).astype(float)

    if np.any(sigma_flux <= 0.0) or not np.all(np.isfinite(sigma_flux)):
        raise ValueError(
            "computed sigma_flux_fraction values must be finite and positive."
        )

    return sigma_flux


def add_gaussian_noise(
    noiseless_flux: Sequence[float] | np.ndarray,
    sigma_flux_fraction: Sequence[float] | np.ndarray,
    random_seed: int | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Add reproducible Gaussian noise to a noiseless flux array."""
    if random_seed is not None and rng is not None:
        raise ValueError("Pass either random_seed or rng, not both.")

    flux = _as_1d_float_array(noiseless_flux, "noiseless_flux")
    sigma = _as_1d_float_array(sigma_flux_fraction, "sigma_flux_fraction")

    try:
        flux_grid, sigma_grid = np.broadcast_arrays(flux, sigma)
    except ValueError as exc:
        raise ValueError(
            "noiseless_flux and sigma_flux_fraction must be broadcast-compatible."
        ) from exc

    if np.any(sigma_grid <= 0.0):
        raise ValueError("sigma_flux_fraction must be positive.")

    generator = rng if rng is not None else np.random.default_rng(random_seed)
    noise = generator.normal(loc=0.0, scale=sigma_grid, size=flux_grid.shape)

    return np.asarray(flux_grid + noise, dtype=float)


def simulate_photsat_light_curve(
    observations: pd.DataFrame,
    period_days: float,
    epoch_days: float,
    duration_days: float,
    depth_flux: float,
    magnitude: float,
    color_bin: str,
    random_seed: int | None = None,
    rng: np.random.Generator | None = None,
    band_column: str = "photsat_band",
    time_zero: str | pd.Timestamp | None = None,
    relation: str = "gaia_g",
    exposure_time_s: float = 1.0,
    n_obs: int | float = PHOTSAT_ONBOARD_COADD_NOBS,
) -> pd.DataFrame:
    """Simulate a noisy PhotSat light curve on selected observation rows."""
    if random_seed is not None and rng is not None:
        raise ValueError("Pass either random_seed or rng, not both.")

    period_days, duration_days = validate_periodic_event_parameters(
        period_days=period_days,
        duration_days=duration_days,
    )
    epoch_days = float(epoch_days)
    depth_flux = _validate_depth_flux(depth_flux)

    if not np.isfinite(epoch_days):
        raise ValueError("epoch_days must be finite.")

    observations = observations.reset_index(drop=True).copy()
    if band_column not in observations.columns:
        raise ValueError(f"observations must contain a {band_column!r} column.")

    time_day = _time_days_from_observations(observations, time_zero=time_zero)
    bands = _validate_science_bands(observations[band_column].to_numpy())
    sigma_flux = sigma_flux_for_observations(
        observations=observations,
        magnitude=magnitude,
        color_bin=color_bin,
        band_column=band_column,
        relation=relation,
        exposure_time_s=exposure_time_s,
        n_obs=n_obs,
    )
    event_sampling = periodic_event_sampling_table(
        time_days=time_day,
        period_days=period_days,
        epoch_days=epoch_days,
        duration_days=duration_days,
    )
    noiseless_flux, in_event = box_event_flux_model(
        time_days=time_day,
        period_days=period_days,
        epoch_days=epoch_days,
        duration_days=duration_days,
        depth_flux=depth_flux,
    )
    noisy_flux = add_gaussian_noise(
        noiseless_flux=noiseless_flux,
        sigma_flux_fraction=sigma_flux,
        random_seed=random_seed,
        rng=rng,
    )

    output = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(observations["timestamp"], errors="coerce"),
            "time_day": time_day,
            "photsat_band": bands,
            "in_event": in_event,
            "noiseless_flux": noiseless_flux,
            "sigma_flux_fraction": sigma_flux,
            "noisy_flux": noisy_flux,
            "flux_residual": noisy_flux - noiseless_flux,
            "event_phase": event_sampling["phase"].to_numpy(dtype=float),
            "event_cycle": event_sampling["nearest_event_index"].to_numpy(dtype=int),
            "period_days": float(period_days),
            "epoch_days": float(epoch_days),
            "duration_days": float(duration_days),
            "depth_flux": float(depth_flux),
            "gaia_g_mag": float(magnitude),
            "color_bin": str(color_bin),
        }
    )

    for column in ("angular_separation_deg", "fov_x_deg", "fov_y_deg"):
        if column in observations.columns:
            output[column] = observations[column].to_numpy()
        else:
            output[column] = np.nan

    return output


def summarize_synthetic_light_curve(
    light_curve: pd.DataFrame,
    depth_flux: float | None = None,
) -> dict[str, Any]:
    """Return compact diagnostics for a synthetic PhotSat light curve."""
    required_columns = {
        "photsat_band",
        "in_event",
        "sigma_flux_fraction",
        "noisy_flux",
    }
    missing_columns = sorted(required_columns - set(light_curve.columns))

    if missing_columns:
        raise ValueError(f"Missing required light-curve columns: {missing_columns}")

    bands = _validate_science_bands(light_curve["photsat_band"].to_numpy())
    in_event = light_curve["in_event"].to_numpy(dtype=bool)
    sigma = _as_1d_float_array(
        light_curve["sigma_flux_fraction"].to_numpy(dtype=float),
        "sigma_flux_fraction",
    )
    noisy_flux = _as_1d_float_array(
        light_curve["noisy_flux"].to_numpy(dtype=float),
        "noisy_flux",
    )

    if len(in_event) != len(light_curve) or len(sigma) != len(light_curve):
        raise ValueError("light-curve diagnostic columns must have matching lengths.")

    if depth_flux is None:
        if "depth_flux" not in light_curve.columns:
            raise ValueError(
                "depth_flux must be passed when light_curve has no 'depth_flux' column."
            )
        unique_depths = light_curve["depth_flux"].dropna().unique()
        if len(unique_depths) != 1:
            raise ValueError("light_curve must contain exactly one depth_flux value.")
        depth_flux = float(unique_depths[0])

    depth_flux = _validate_depth_flux(depth_flux)

    n_in_event = int(in_event.sum())
    n_out_event = int((~in_event).sum())
    in_event_sigma = sigma[in_event]

    if n_in_event > 0:
        effective_sigma = combine_sigma_flux_fraction(in_event_sigma)
        expected_event_snr = event_snr_from_flux_uncertainties(
            depth_flux=depth_flux,
            sigma_flux_fraction=in_event_sigma,
        )
    else:
        effective_sigma = np.nan
        expected_event_snr = 0.0

    if n_in_event > 0 and n_out_event > 0:
        measured_event_depth = float(
            np.mean(noisy_flux[~in_event]) - np.mean(noisy_flux[in_event])
        )
        measured_event_snr = (
            float(measured_event_depth / effective_sigma)
            if np.isfinite(effective_sigma) and effective_sigma > 0.0
            else np.nan
        )
    else:
        measured_event_depth = np.nan
        measured_event_snr = np.nan

    return {
        "n_observations": int(len(light_curve)),
        "n_in_event_points": n_in_event,
        "n_out_event_points": n_out_event,
        "n_wide_points": int((bands == "WIDE").sum()),
        "n_red_points": int((bands == "RED").sum()),
        "n_wide_in_event_points": int(((bands == "WIDE") & in_event).sum()),
        "n_red_in_event_points": int(((bands == "RED") & in_event).sum()),
        "depth_flux": float(depth_flux),
        "median_sigma_flux_fraction": float(np.median(sigma)),
        "effective_sigma_flux_fraction": float(effective_sigma),
        "expected_event_snr": float(expected_event_snr),
        "measured_event_depth_simple": measured_event_depth,
        "measured_event_snr_simple": measured_event_snr,
    }
