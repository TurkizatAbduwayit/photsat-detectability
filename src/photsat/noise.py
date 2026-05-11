"""PhotSat photometric-noise and simple detectability utilities.

The coefficients in this module are taken from the PhotSat performance note,
Table 6. They describe one-second exposure magnitude uncertainties through
linear relations of the form ``log(sigma_mag_1s) = a + b * magnitude``.

For the Gaia-G filter/color-bin relations used in Fig. 15, ``log`` is treated
as base 10. The general PhotSat-magnitude relation is stored as a natural-log
relation because the published coefficients are the natural-log equivalent of
``sigma = 10 ** (0.4 * m - 5.1)``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

LogBase = Literal["log10", "ln"]

MAG_TO_FLUX_FACTOR = 2.5 / np.log(10.0)
PHOTSAT_ONBOARD_COADD_NOBS = 50


@dataclass(frozen=True)
class PhotSatNoiseCoefficient:
    """Linear noise-law coefficients for one-second PhotSat exposures.

    Parameters
    ----------
    filter_name
        PhotSat bandpass name. ``WIDE`` is also the baseline VIS1 relation.
    relation
        Magnitude system used on the x-axis: ``gaia_g`` or ``photsat_mag``.
    color_bin
        Short internal label for the Gaia colour range.
    color_label
        Human-readable colour-bin label.
    color_min, color_max
        Numeric colour-bin limits when available.
    a, b
        Linear coefficients in ``log(sigma_mag_1s) = a + b * magnitude``.
    log_base
        Logarithm base used by the coefficient pair.
    """

    filter_name: str
    relation: str
    color_bin: str
    color_label: str
    color_min: float | None
    color_max: float | None
    a: float
    b: float
    log_base: LogBase = "log10"


GENERAL_PHOTSAT_COEFFICIENT = PhotSatNoiseCoefficient(
    filter_name="PHOTSAT",
    relation="photsat_mag",
    color_bin="all",
    color_label="all colours",
    color_min=None,
    color_max=None,
    a=-11.70,
    b=0.92,
    log_base="ln",
)

GAIA_G_COEFFICIENTS: dict[str, dict[str, PhotSatNoiseCoefficient]] = {
    "UV": {
        "blue": PhotSatNoiseCoefficient(
            filter_name="UV",
            relation="gaia_g",
            color_bin="blue",
            color_label="-0.3 < GBP - GRP < -0.2",
            color_min=-0.3,
            color_max=-0.2,
            a=-5.23,
            b=0.40,
        ),
        "near_zero": PhotSatNoiseCoefficient(
            filter_name="UV",
            relation="gaia_g",
            color_bin="near_zero",
            color_label="-0.1 < GBP - GRP < 0.0",
            color_min=-0.1,
            color_max=0.0,
            a=-4.91,
            b=0.40,
        ),
        "solar": PhotSatNoiseCoefficient(
            filter_name="UV",
            relation="gaia_g",
            color_bin="solar",
            color_label="0.8 < GBP - GRP < 0.9",
            color_min=0.8,
            color_max=0.9,
            a=-3.65,
            b=0.40,
        ),
        "red": PhotSatNoiseCoefficient(
            filter_name="UV",
            relation="gaia_g",
            color_bin="red",
            color_label="1.9 < GBP - GRP < 2.0",
            color_min=1.9,
            color_max=2.0,
            a=-2.45,
            b=0.40,
        ),
    },
    "WIDE": {
        "blue": PhotSatNoiseCoefficient(
            filter_name="WIDE",
            relation="gaia_g",
            color_bin="blue",
            color_label="-0.3 < GBP - GRP < -0.2",
            color_min=-0.3,
            color_max=-0.2,
            a=-4.99,
            b=0.40,
        ),
        "near_zero": PhotSatNoiseCoefficient(
            filter_name="WIDE",
            relation="gaia_g",
            color_bin="near_zero",
            color_label="-0.1 < GBP - GRP < 0.0",
            color_min=-0.1,
            color_max=0.0,
            a=-5.01,
            b=0.40,
        ),
        "solar": PhotSatNoiseCoefficient(
            filter_name="WIDE",
            relation="gaia_g",
            color_bin="solar",
            color_label="0.8 < GBP - GRP < 0.9",
            color_min=0.8,
            color_max=0.9,
            a=-5.07,
            b=0.40,
        ),
        "red": PhotSatNoiseCoefficient(
            filter_name="WIDE",
            relation="gaia_g",
            color_bin="red",
            color_label="1.9 < GBP - GRP < 2.0",
            color_min=1.9,
            color_max=2.0,
            a=-5.08,
            b=0.40,
        ),
    },
    "RED": {
        "blue": PhotSatNoiseCoefficient(
            filter_name="RED",
            relation="gaia_g",
            color_bin="blue",
            color_label="-0.3 < GBP - GRP < -0.2",
            color_min=-0.3,
            color_max=-0.2,
            a=-4.89,
            b=0.40,
        ),
        "near_zero": PhotSatNoiseCoefficient(
            filter_name="RED",
            relation="gaia_g",
            color_bin="near_zero",
            color_label="-0.1 < GBP - GRP < 0.0",
            color_min=-0.1,
            color_max=0.0,
            a=-4.94,
            b=0.40,
        ),
        "solar": PhotSatNoiseCoefficient(
            filter_name="RED",
            relation="gaia_g",
            color_bin="solar",
            color_label="0.8 < GBP - GRP < 0.9",
            color_min=0.8,
            color_max=0.9,
            a=-5.13,
            b=0.40,
        ),
        "red": PhotSatNoiseCoefficient(
            filter_name="RED",
            relation="gaia_g",
            color_bin="red",
            color_label="1.9 < GBP - GRP < 2.0",
            color_min=1.9,
            color_max=2.0,
            a=-5.26,
            b=0.40,
        ),
    },
}

_FILTER_ALIASES = {
    "VIS1": "WIDE",
    "WIDE/VIS1": "WIDE",
}


def _normalize_filter_name(filter_name: str) -> str:
    """Return the canonical internal filter name."""
    normalized = filter_name.strip().upper()
    return _FILTER_ALIASES.get(normalized, normalized)


def _as_float_array(values: float | np.ndarray, name: str) -> np.ndarray:
    """Return values as a finite float numpy array."""
    array = np.asarray(values, dtype=float)

    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values.")

    return array


def _maybe_scalar(
    _original: float | np.ndarray,
    values: np.ndarray,
) -> float | np.ndarray:
    """Return a Python float when the computed output is scalar."""
    values_array = np.asarray(values)

    if values_array.ndim == 0:
        return float(values_array)

    return values


def list_noise_coefficients() -> list[PhotSatNoiseCoefficient]:
    """Return all available PhotSat noise-law coefficients."""
    coefficients = [GENERAL_PHOTSAT_COEFFICIENT]
    for filter_coefficients in GAIA_G_COEFFICIENTS.values():
        coefficients.extend(filter_coefficients.values())
    return coefficients


def select_noise_coefficient(
    filter_name: str = "WIDE",
    color_bin: str = "solar",
    relation: str = "gaia_g",
) -> PhotSatNoiseCoefficient:
    """Select a PhotSat one-second noise coefficient.

    Parameters
    ----------
    filter_name
        ``UV``, ``WIDE``/``VIS1``, ``RED``, or ``PHOTSAT`` for the general
        PhotSat-magnitude relation.
    color_bin
        Gaia colour-bin key. Available keys for UV/WIDE/RED are ``blue``,
        ``near_zero``, ``solar``, and ``red``. Use ``all`` for the general
        PhotSat-magnitude relation.
    relation
        ``gaia_g`` for filter-specific relations or ``photsat_mag`` for the
        general PhotSat-magnitude relation.
    """
    relation = relation.strip().lower()
    filter_key = _normalize_filter_name(filter_name)
    color_key = color_bin.strip().lower()

    if relation == "photsat_mag":
        if filter_key != "PHOTSAT" or color_key != "all":
            raise ValueError(
                "The photsat_mag relation is only available for "
                "filter_name='PHOTSAT' and color_bin='all'."
            )
        return GENERAL_PHOTSAT_COEFFICIENT

    if relation != "gaia_g":
        raise ValueError("relation must be either 'gaia_g' or 'photsat_mag'.")

    if filter_key not in GAIA_G_COEFFICIENTS:
        available = sorted(GAIA_G_COEFFICIENTS)
        raise ValueError(f"Unknown filter_name={filter_name!r}; available: {available}")

    filter_coefficients = GAIA_G_COEFFICIENTS[filter_key]
    if color_key not in filter_coefficients:
        available = sorted(filter_coefficients)
        raise ValueError(f"Unknown color_bin={color_bin!r}; available: {available}")

    return filter_coefficients[color_key]


def photometric_sigma_mag_1s(
    magnitude: float | np.ndarray,
    filter_name: str = "WIDE",
    color_bin: str = "solar",
    relation: str = "gaia_g",
) -> float | np.ndarray:
    """Estimate one-second PhotSat magnitude uncertainty.

    The returned value is a magnitude uncertainty, not a flux uncertainty.
    For the default ``WIDE``/``VIS1`` relation, ``magnitude`` is Gaia G.
    """
    coefficient = select_noise_coefficient(
        filter_name=filter_name,
        color_bin=color_bin,
        relation=relation,
    )
    magnitude_array = _as_float_array(magnitude, "magnitude")
    log_sigma = coefficient.a + coefficient.b * magnitude_array

    if coefficient.log_base == "log10":
        sigma = np.power(10.0, log_sigma)
    elif coefficient.log_base == "ln":
        sigma = np.exp(log_sigma)
    else:  # pragma: no cover - protects against future invalid constants.
        raise ValueError(f"Unsupported log_base={coefficient.log_base!r}")

    return _maybe_scalar(magnitude, sigma)


def scale_sigma_mag(
    sigma_mag_1s: float | np.ndarray,
    exposure_time_s: float = 1.0,
    n_obs: int | float = 1,
) -> float | np.ndarray:
    """Scale a one-second magnitude uncertainty to another exposure/coadd.

    The scaling follows ``sigma = sigma_1 / sqrt(exposure_time_s * n_obs)``.
    """
    sigma_array = _as_float_array(sigma_mag_1s, "sigma_mag_1s")
    exposure_time_s = float(exposure_time_s)
    n_obs = float(n_obs)

    if np.any(sigma_array < 0.0):
        raise ValueError("sigma_mag_1s must be non-negative.")

    if not np.isfinite(exposure_time_s) or exposure_time_s <= 0.0:
        raise ValueError("exposure_time_s must be a finite positive number.")

    if not np.isfinite(n_obs) or n_obs <= 0.0:
        raise ValueError("n_obs must be a finite positive number.")

    scaled = sigma_array / np.sqrt(exposure_time_s * n_obs)
    return _maybe_scalar(sigma_mag_1s, scaled)


def photometric_sigma_mag(
    magnitude: float | np.ndarray,
    filter_name: str = "WIDE",
    color_bin: str = "solar",
    relation: str = "gaia_g",
    exposure_time_s: float = 1.0,
    n_obs: int | float = 1,
) -> float | np.ndarray:
    """Estimate PhotSat magnitude uncertainty for a chosen observing setup."""
    sigma_1s = photometric_sigma_mag_1s(
        magnitude=magnitude,
        filter_name=filter_name,
        color_bin=color_bin,
        relation=relation,
    )
    return scale_sigma_mag(
        sigma_mag_1s=sigma_1s,
        exposure_time_s=exposure_time_s,
        n_obs=n_obs,
    )


def mag_uncertainty_to_flux_fraction(
    sigma_mag: float | np.ndarray,
) -> float | np.ndarray:
    """Convert small magnitude uncertainty to fractional flux uncertainty.

    Uses the small-error approximation ``dm ~= 1.085736 * dF/F``.
    """
    sigma_array = _as_float_array(sigma_mag, "sigma_mag")

    if np.any(sigma_array < 0.0):
        raise ValueError("sigma_mag must be non-negative.")

    flux_fraction = sigma_array / MAG_TO_FLUX_FACTOR
    return _maybe_scalar(sigma_mag, flux_fraction)


def transit_depth_from_radius_ratio(
    radius_ratio: float | np.ndarray,
) -> float | np.ndarray:
    """Return transit depth ``delta ~= (Rp / Rs)^2`` for a radius ratio."""
    ratio_array = _as_float_array(radius_ratio, "radius_ratio")

    if np.any(ratio_array < 0.0):
        raise ValueError("radius_ratio must be non-negative.")

    depth = np.square(ratio_array)
    return _maybe_scalar(radius_ratio, depth)


def single_point_snr(
    depth_flux: float | np.ndarray,
    sigma_flux_fraction: float | np.ndarray,
) -> float | np.ndarray:
    """Return per-point signal-to-noise ratio for a box-like event depth."""
    depth_array = _as_float_array(depth_flux, "depth_flux")
    sigma_array = _as_float_array(sigma_flux_fraction, "sigma_flux_fraction")

    if np.any(depth_array < 0.0):
        raise ValueError("depth_flux must be non-negative.")

    if np.any(sigma_array <= 0.0):
        raise ValueError("sigma_flux_fraction must be positive.")

    snr = depth_array / sigma_array
    return _maybe_scalar(depth_flux, snr)


def event_snr(
    depth_flux: float | np.ndarray,
    sigma_flux_fraction: float | np.ndarray,
    n_in_event_points: int | float | np.ndarray,
) -> float | np.ndarray:
    """Return approximate multi-point event S/N for a box-like signal."""
    n_array = _as_float_array(n_in_event_points, "n_in_event_points")

    if np.any(n_array < 0.0):
        raise ValueError("n_in_event_points must be non-negative.")

    snr_single = single_point_snr(
        depth_flux=depth_flux,
        sigma_flux_fraction=sigma_flux_fraction,
    )
    event = np.asarray(snr_single, dtype=float) * np.sqrt(n_array)
    return _maybe_scalar(n_in_event_points, event)


def estimate_detectability_threshold(
    sigma_flux_fraction: float | np.ndarray,
    n_in_event_points: int | float | np.ndarray,
    snr_threshold: float = 7.1,
) -> float | np.ndarray:
    """Estimate minimum box-event depth required for a target S/N threshold."""
    sigma_array = _as_float_array(sigma_flux_fraction, "sigma_flux_fraction")
    n_array = _as_float_array(n_in_event_points, "n_in_event_points")
    snr_threshold = float(snr_threshold)

    if np.any(sigma_array <= 0.0):
        raise ValueError("sigma_flux_fraction must be positive.")

    if np.any(n_array <= 0.0):
        raise ValueError("n_in_event_points must be positive.")

    if not np.isfinite(snr_threshold) or snr_threshold <= 0.0:
        raise ValueError("snr_threshold must be a finite positive number.")

    depth = snr_threshold * sigma_array / np.sqrt(n_array)
    return _maybe_scalar(sigma_flux_fraction, depth)


def photometric_sigma_mag_for_bands(
    magnitude: float | np.ndarray,
    bands: str | Sequence[str] | np.ndarray,
    color_bin: str = "solar",
    relation: str = "gaia_g",
    exposure_time_s: float = 1.0,
    n_obs: int | float = PHOTSAT_ONBOARD_COADD_NOBS,
) -> float | np.ndarray:
    """Estimate magnitude uncertainty for one or more PhotSat bands.

    Parameters
    ----------
    magnitude
        Gaia G magnitude when using the default ``relation='gaia_g'``.
    bands
        PhotSat band label or labels. Supported labels are ``UV``, ``WIDE``,
        ``VIS1``, ``WIDE/VIS1``, and ``RED``.
    color_bin
        Gaia colour-bin key: ``blue``, ``near_zero``, ``solar``, or ``red``.
    relation
        Currently expected to be ``gaia_g`` for band-specific uncertainties.
    exposure_time_s, n_obs
        Exposure/coadd scaling parameters. The default corresponds to the
        PhotSat onboard 50 x 1 s coadd used in the Module 6 baseline.

    Returns
    -------
    float or numpy.ndarray
        Magnitude uncertainty for each requested band.
    """
    magnitude_array = _as_float_array(magnitude, "magnitude")
    raw_bands = np.asarray(bands, dtype=object)

    try:
        magnitude_grid, band_grid = np.broadcast_arrays(magnitude_array, raw_bands)
    except ValueError as exc:
        raise ValueError("magnitude and bands must be broadcast-compatible.") from exc

    normalized_bands = np.asarray(
        [_normalize_filter_name(str(band)) for band in band_grid.ravel()],
        dtype=object,
    ).reshape(band_grid.shape)

    sigma = np.empty(magnitude_grid.shape, dtype=float)

    for filter_name in np.unique(normalized_bands):
        if filter_name not in GAIA_G_COEFFICIENTS:
            available = sorted(GAIA_G_COEFFICIENTS)
            raise ValueError(
                f"Unsupported band={filter_name!r}; available bands: {available}"
            )

        mask = normalized_bands == filter_name
        sigma[mask] = photometric_sigma_mag(
            magnitude=magnitude_grid[mask],
            filter_name=filter_name,
            color_bin=color_bin,
            relation=relation,
            exposure_time_s=exposure_time_s,
            n_obs=n_obs,
        )

    return _maybe_scalar(magnitude, sigma)


def photometric_sigma_flux_fraction_for_bands(
    magnitude: float | np.ndarray,
    bands: str | Sequence[str] | np.ndarray,
    color_bin: str = "solar",
    relation: str = "gaia_g",
    exposure_time_s: float = 1.0,
    n_obs: int | float = PHOTSAT_ONBOARD_COADD_NOBS,
) -> float | np.ndarray:
    """Estimate fractional-flux uncertainty for one or more PhotSat bands."""
    sigma_mag = photometric_sigma_mag_for_bands(
        magnitude=magnitude,
        bands=bands,
        color_bin=color_bin,
        relation=relation,
        exposure_time_s=exposure_time_s,
        n_obs=n_obs,
    )
    return mag_uncertainty_to_flux_fraction(sigma_mag)


def effective_sigma_flux_fraction(
    sigma_flux_fraction: float | np.ndarray,
) -> float:
    """Return inverse-variance combined uncertainty for independent points."""
    sigma_array = _as_float_array(sigma_flux_fraction, "sigma_flux_fraction")

    if sigma_array.size == 0:
        raise ValueError("sigma_flux_fraction must contain at least one value.")

    if np.any(sigma_array <= 0.0):
        raise ValueError("sigma_flux_fraction must be positive.")

    inverse_variance_sum = np.sum(1.0 / np.square(sigma_array))
    return float(1.0 / np.sqrt(inverse_variance_sum))


def event_snr_from_flux_uncertainties(
    depth_flux: float | np.ndarray,
    sigma_flux_fraction: float | np.ndarray,
) -> float | np.ndarray:
    """Return event S/N for independent points with possibly different errors."""
    depth_array = _as_float_array(depth_flux, "depth_flux")

    if np.any(depth_array < 0.0):
        raise ValueError("depth_flux must be non-negative.")

    effective_sigma = effective_sigma_flux_fraction(sigma_flux_fraction)
    snr = depth_array / effective_sigma

    return _maybe_scalar(depth_flux, snr)


def estimate_depth_threshold_from_flux_uncertainties(
    sigma_flux_fraction: float | np.ndarray,
    snr_threshold: float = 7.1,
) -> float:
    """Estimate minimum event depth for a target S/N with unequal errors."""
    snr_threshold = float(snr_threshold)

    if not np.isfinite(snr_threshold) or snr_threshold <= 0.0:
        raise ValueError("snr_threshold must be a finite positive number.")

    effective_sigma = effective_sigma_flux_fraction(sigma_flux_fraction)
    return float(snr_threshold * effective_sigma)
