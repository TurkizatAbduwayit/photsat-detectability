"""Field-of-view geometry utilities for PhotSat.

This module keeps PhotSat-specific footprint logic separate from generic
coordinate utilities. The current realistic first-pass model is an ideal
8 deg x 8 deg square footprint divided into four 4 deg x 4 deg WIDE/RED
quadrants.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from photsat.coordinates import angular_separation_deg
from photsat.coordinates import is_within_circular_fov as _legacy_circular_mask

ArrayLikeFloat = float | np.ndarray


def _angular_half_width_to_projected_deg(half_angle_deg: float) -> float:
    """Convert an angular half-width to a gnomonic projected half-width."""
    return float(np.rad2deg(np.tan(np.deg2rad(half_angle_deg))))


def _to_scalar_if_needed(value: np.ndarray) -> float | np.ndarray:
    """Return a Python float for scalar arrays; otherwise return the array."""
    if np.ndim(value) == 0:
        return float(value)
    return value


def _to_bool_scalar_if_needed(value: np.ndarray) -> bool | np.ndarray:
    """Return a Python bool for scalar boolean arrays; otherwise return the array."""
    if np.ndim(value) == 0:
        return bool(value)
    return value


def _wrap_delta_ra_deg(
    target_ra_deg: ArrayLikeFloat,
    pointing_ra_deg: ArrayLikeFloat,
) -> float | np.ndarray:
    """Return target-minus-pointing RA difference in [-180, 180) degrees."""
    delta = (np.asarray(target_ra_deg) - np.asarray(pointing_ra_deg) + 180.0) % 360.0
    delta = delta - 180.0
    return _to_scalar_if_needed(delta)


def sky_offsets_deg(
    target_ra_deg: ArrayLikeFloat,
    target_dec_deg: ArrayLikeFloat,
    pointing_ra_deg: ArrayLikeFloat,
    pointing_dec_deg: ArrayLikeFloat,
) -> tuple[float | np.ndarray, float | np.ndarray]:
    """Project target coordinates onto the local tangent plane of a pointing.

    Parameters
    ----------
    target_ra_deg, target_dec_deg
        Target right ascension and declination in degrees.
    pointing_ra_deg, pointing_dec_deg
        Pointing-center right ascension and declination in degrees. These may
        be scalars or numpy arrays.

    Returns
    -------
    tuple
        ``(x_offset_deg, y_offset_deg)`` in tangent-plane degrees. Positive
        ``x`` points approximately toward increasing RA/east, and positive
        ``y`` points approximately toward increasing Dec/north.

    Notes
    -----
    The implementation uses the gnomonic projection centered on each pointing.
    This is more appropriate for a square detector footprint than applying a
    circular great-circle distance threshold. The FoV is small enough that the
    projection is well behaved for valid PhotSat candidates.
    """
    target_dec = np.asarray(target_dec_deg, dtype=float)
    pointing_dec = np.asarray(pointing_dec_deg, dtype=float)

    delta_ra_rad = np.deg2rad(_wrap_delta_ra_deg(target_ra_deg, pointing_ra_deg))
    target_dec_rad = np.deg2rad(target_dec)
    pointing_dec_rad = np.deg2rad(pointing_dec)

    sin_target_dec = np.sin(target_dec_rad)
    cos_target_dec = np.cos(target_dec_rad)
    sin_pointing_dec = np.sin(pointing_dec_rad)
    cos_pointing_dec = np.cos(pointing_dec_rad)

    cos_c = (
        sin_pointing_dec * sin_target_dec
        + cos_pointing_dec * cos_target_dec * np.cos(delta_ra_rad)
    )

    with np.errstate(divide="ignore", invalid="ignore"):
        x_rad = cos_target_dec * np.sin(delta_ra_rad) / cos_c
        y_rad = (
            cos_pointing_dec * sin_target_dec
            - sin_pointing_dec * cos_target_dec * np.cos(delta_ra_rad)
        ) / cos_c

    x_deg = np.rad2deg(x_rad)
    y_deg = np.rad2deg(y_rad)

    return _to_scalar_if_needed(x_deg), _to_scalar_if_needed(y_deg)


def rotate_offsets_deg(
    x_offset_deg: ArrayLikeFloat,
    y_offset_deg: ArrayLikeFloat,
    roll_angle_deg: float = 0.0,
) -> tuple[float | np.ndarray, float | np.ndarray]:
    """Rotate sky-plane offsets into detector-aligned coordinates.

    For ``roll_angle_deg = 0``, detector ``x`` is aligned with sky east and
    detector ``y`` is aligned with sky north. A positive roll means that the
    detector ``+x`` axis is rotated counter-clockwise on the sky. Therefore the
    sky offsets are rotated by ``-roll`` to obtain detector coordinates.
    """
    x = np.asarray(x_offset_deg, dtype=float)
    y = np.asarray(y_offset_deg, dtype=float)
    theta = np.deg2rad(float(roll_angle_deg))

    x_detector = x * np.cos(theta) + y * np.sin(theta)
    y_detector = -x * np.sin(theta) + y * np.cos(theta)

    return _to_scalar_if_needed(x_detector), _to_scalar_if_needed(y_detector)


def is_within_circular_fov(
    target_ra_deg: float,
    target_dec_deg: float,
    pointing_ra_deg: float | np.ndarray,
    pointing_dec_deg: float | np.ndarray,
    fov_radius_deg: float,
) -> bool | np.ndarray:
    """Backward-compatible circular FoV mask wrapper."""
    return _legacy_circular_mask(
        target_ra_deg=target_ra_deg,
        target_dec_deg=target_dec_deg,
        pointing_ra_deg=pointing_ra_deg,
        pointing_dec_deg=pointing_dec_deg,
        fov_radius_deg=fov_radius_deg,
    )


def is_within_rectangular_fov(
    target_ra_deg: float,
    target_dec_deg: float,
    pointing_ra_deg: float | np.ndarray,
    pointing_dec_deg: float | np.ndarray,
    width_deg: float,
    height_deg: float,
    roll_angle_deg: float = 0.0,
) -> bool | np.ndarray:
    """Return whether a target lies inside a rectangular tangent-plane FoV."""
    model = RectangularFOV(
        width_deg=width_deg,
        height_deg=height_deg,
        roll_angle_deg=roll_angle_deg,
    )
    return model.contains(
        target_ra_deg=target_ra_deg,
        target_dec_deg=target_dec_deg,
        pointing_ra_deg=pointing_ra_deg,
        pointing_dec_deg=pointing_dec_deg,
    )


@dataclass(frozen=True)
class CircularFOV:
    """Circular field-of-view model used for backwards compatibility."""

    radius_deg: float = 4.0
    name: str = "circular"

    def __post_init__(self) -> None:
        if self.radius_deg < 0.0:
            raise ValueError("radius_deg must be non-negative.")

    def contains(
        self,
        target_ra_deg: float,
        target_dec_deg: float,
        pointing_ra_deg: float | np.ndarray,
        pointing_dec_deg: float | np.ndarray,
    ) -> bool | np.ndarray:
        """Return True where the target is inside the circular FoV."""
        return is_within_circular_fov(
            target_ra_deg=target_ra_deg,
            target_dec_deg=target_dec_deg,
            pointing_ra_deg=pointing_ra_deg,
            pointing_dec_deg=pointing_dec_deg,
            fov_radius_deg=self.radius_deg,
        )

    def evaluate(
        self,
        target_ra_deg: float,
        target_dec_deg: float,
        pointing_ra_deg: float | np.ndarray,
        pointing_dec_deg: float | np.ndarray,
    ) -> dict[str, Any]:
        """Return mask and diagnostic columns for this FoV model."""
        x_offset_deg, y_offset_deg = sky_offsets_deg(
            target_ra_deg=target_ra_deg,
            target_dec_deg=target_dec_deg,
            pointing_ra_deg=pointing_ra_deg,
            pointing_dec_deg=pointing_dec_deg,
        )
        separation_deg = angular_separation_deg(
            target_ra_deg,
            target_dec_deg,
            pointing_ra_deg,
            pointing_dec_deg,
        )
        in_fov = np.asarray(separation_deg) <= self.radius_deg

        return {
            "in_fov": _to_bool_scalar_if_needed(in_fov),
            "target_offset_x_deg": x_offset_deg,
            "target_offset_y_deg": y_offset_deg,
            "fov_x_deg": x_offset_deg,
            "fov_y_deg": y_offset_deg,
            "angular_separation_deg": separation_deg,
            "fov_model_name": self.name,
        }


@dataclass(frozen=True)
class RectangularFOV:
    """Rectangular FoV model on the local tangent plane."""

    width_deg: float
    height_deg: float
    roll_angle_deg: float = 0.0
    name: str = "rectangular"

    def __post_init__(self) -> None:
        if self.width_deg <= 0.0:
            raise ValueError("width_deg must be positive.")
        if self.height_deg <= 0.0:
            raise ValueError("height_deg must be positive.")

    @property
    def half_width_deg(self) -> float:
        """Half-width of the rectangle in degrees."""
        return self.width_deg / 2.0

    @property
    def half_height_deg(self) -> float:
        """Half-height of the rectangle in angular degrees."""
        return self.height_deg / 2.0

    @property
    def half_width_projected_deg(self) -> float:
        """Half-width in gnomonic projected degrees."""
        return _angular_half_width_to_projected_deg(self.half_width_deg)

    @property
    def half_height_projected_deg(self) -> float:
        """Half-height in gnomonic projected degrees."""
        return _angular_half_width_to_projected_deg(self.half_height_deg)

    @property
    def half_diagonal_deg(self) -> float:
        """Approximate angular half-diagonal of the rectangle in degrees."""
        return float(np.hypot(self.half_width_deg, self.half_height_deg))

    def contains(
        self,
        target_ra_deg: float,
        target_dec_deg: float,
        pointing_ra_deg: float | np.ndarray,
        pointing_dec_deg: float | np.ndarray,
    ) -> bool | np.ndarray:
        """Return True where the target is inside the rectangular FoV."""
        evaluation = self.evaluate(
            target_ra_deg=target_ra_deg,
            target_dec_deg=target_dec_deg,
            pointing_ra_deg=pointing_ra_deg,
            pointing_dec_deg=pointing_dec_deg,
        )
        return evaluation["in_fov"]

    def evaluate(
        self,
        target_ra_deg: float,
        target_dec_deg: float,
        pointing_ra_deg: float | np.ndarray,
        pointing_dec_deg: float | np.ndarray,
    ) -> dict[str, Any]:
        """Return mask and diagnostic columns for this FoV model."""
        x_offset_deg, y_offset_deg = sky_offsets_deg(
            target_ra_deg=target_ra_deg,
            target_dec_deg=target_dec_deg,
            pointing_ra_deg=pointing_ra_deg,
            pointing_dec_deg=pointing_dec_deg,
        )
        fov_x_deg, fov_y_deg = rotate_offsets_deg(
            x_offset_deg=x_offset_deg,
            y_offset_deg=y_offset_deg,
            roll_angle_deg=self.roll_angle_deg,
        )
        separation_deg = angular_separation_deg(
            target_ra_deg,
            target_dec_deg,
            pointing_ra_deg,
            pointing_dec_deg,
        )

        in_fov = (
            (np.abs(np.asarray(fov_x_deg)) <= self.half_width_projected_deg)
            & (np.abs(np.asarray(fov_y_deg)) <= self.half_height_projected_deg)
            & (np.asarray(separation_deg) <= self.half_diagonal_deg)
        )

        return {
            "in_fov": _to_bool_scalar_if_needed(in_fov),
            "target_offset_x_deg": x_offset_deg,
            "target_offset_y_deg": y_offset_deg,
            "fov_x_deg": fov_x_deg,
            "fov_y_deg": fov_y_deg,
            "angular_separation_deg": separation_deg,
            "fov_model_name": self.name,
        }

    def footprint_vertices_deg(self) -> np.ndarray:
        """Return closed rectangle vertices in detector coordinates."""
        return np.array(
            [
                [-self.half_width_projected_deg, -self.half_height_projected_deg],
                [self.half_width_projected_deg, -self.half_height_projected_deg],
                [self.half_width_projected_deg, self.half_height_projected_deg],
                [-self.half_width_projected_deg, self.half_height_projected_deg],
                [-self.half_width_projected_deg, -self.half_height_projected_deg],
            ],
            dtype=float,
        )


@dataclass(frozen=True)
class PhotSatFOV:
    """Conservative PhotSat 8 deg x 8 deg square WIDE/RED FoV model."""

    full_width_deg: float = 8.0
    full_height_deg: float = 8.0
    roll_angle_deg: float = 0.0
    valid_bands: tuple[str, ...] = field(default_factory=lambda: ("WIDE", "RED"))
    name: str = "photsat_square"

    def __post_init__(self) -> None:
        if self.full_width_deg <= 0.0:
            raise ValueError("full_width_deg must be positive.")
        if self.full_height_deg <= 0.0:
            raise ValueError("full_height_deg must be positive.")

        valid_band_set = set(self.valid_bands)
        allowed_band_set = {"WIDE", "RED"}
        invalid_bands = valid_band_set - allowed_band_set
        if invalid_bands:
            raise ValueError(f"Unsupported PhotSat band(s): {sorted(invalid_bands)}")
        if not valid_band_set:
            raise ValueError("valid_bands must contain at least one band.")

    @property
    def half_width_deg(self) -> float:
        """Half-width of the PhotSat square footprint in degrees."""
        return self.full_width_deg / 2.0

    @property
    def half_height_deg(self) -> float:
        """Half-height of the PhotSat square footprint in degrees."""
        return self.full_height_deg / 2.0

    @property
    def sector_width_deg(self) -> float:
        """Width of one PhotSat WIDE/RED sector in degrees."""
        return self.full_width_deg / 2.0

    @property
    def sector_height_deg(self) -> float:
        """Height of one PhotSat WIDE/RED sector in angular degrees."""
        return self.full_height_deg / 2.0

    @property
    def half_width_projected_deg(self) -> float:
        """Half-width in gnomonic projected degrees."""
        return _angular_half_width_to_projected_deg(self.half_width_deg)

    @property
    def half_height_projected_deg(self) -> float:
        """Half-height in gnomonic projected degrees."""
        return _angular_half_width_to_projected_deg(self.half_height_deg)

    @property
    def half_diagonal_deg(self) -> float:
        """Approximate angular half-diagonal of the square footprint."""
        return float(np.hypot(self.half_width_deg, self.half_height_deg))

    def contains(
        self,
        target_ra_deg: float,
        target_dec_deg: float,
        pointing_ra_deg: float | np.ndarray,
        pointing_dec_deg: float | np.ndarray,
    ) -> bool | np.ndarray:
        """Return True where the target is in the selected PhotSat bands."""
        evaluation = self.evaluate(
            target_ra_deg=target_ra_deg,
            target_dec_deg=target_dec_deg,
            pointing_ra_deg=pointing_ra_deg,
            pointing_dec_deg=pointing_dec_deg,
        )
        return evaluation["in_fov"]

    def evaluate(
        self,
        target_ra_deg: float,
        target_dec_deg: float,
        pointing_ra_deg: float | np.ndarray,
        pointing_dec_deg: float | np.ndarray,
    ) -> dict[str, Any]:
        """Return mask, offsets, angular separation, and band diagnostics."""
        x_offset_deg, y_offset_deg = sky_offsets_deg(
            target_ra_deg=target_ra_deg,
            target_dec_deg=target_dec_deg,
            pointing_ra_deg=pointing_ra_deg,
            pointing_dec_deg=pointing_dec_deg,
        )
        fov_x_deg, fov_y_deg = rotate_offsets_deg(
            x_offset_deg=x_offset_deg,
            y_offset_deg=y_offset_deg,
            roll_angle_deg=self.roll_angle_deg,
        )
        separation_deg = angular_separation_deg(
            target_ra_deg,
            target_dec_deg,
            pointing_ra_deg,
            pointing_dec_deg,
        )

        fov_x_array = np.asarray(fov_x_deg)
        fov_y_array = np.asarray(fov_y_deg)
        in_square = (
            (np.abs(fov_x_array) <= self.half_width_projected_deg)
            & (np.abs(fov_y_array) <= self.half_height_projected_deg)
            & (np.asarray(separation_deg) <= self.half_diagonal_deg)
        )

        band = self.band_from_detector_offsets(
            fov_x_deg=fov_x_deg,
            fov_y_deg=fov_y_deg,
        )
        selected_band = np.isin(np.asarray(band, dtype=object), self.valid_bands)
        in_fov = in_square & selected_band
        band_with_outside = np.where(in_square, band, "OUT")

        return {
            "in_fov": _to_bool_scalar_if_needed(in_fov),
            "target_offset_x_deg": x_offset_deg,
            "target_offset_y_deg": y_offset_deg,
            "fov_x_deg": fov_x_deg,
            "fov_y_deg": fov_y_deg,
            "angular_separation_deg": separation_deg,
            "photsat_band": band_with_outside,
            "fov_model_name": self.name,
        }

    def band_from_detector_offsets(
        self,
        fov_x_deg: ArrayLikeFloat,
        fov_y_deg: ArrayLikeFloat,
    ) -> str | np.ndarray:
        """Assign WIDE/RED sector labels from detector-aligned offsets.

        The convention follows the provided FoV sequence diagram: top-left and
        bottom-right sectors are WIDE; top-right and bottom-left sectors are RED.
        With ``roll_angle_deg = 0``, top means positive detector ``y`` and right
        means positive detector ``x``.
        """
        x = np.asarray(fov_x_deg, dtype=float)
        y = np.asarray(fov_y_deg, dtype=float)

        is_wide = ((x < 0.0) & (y >= 0.0)) | ((x >= 0.0) & (y < 0.0))
        band = np.where(is_wide, "WIDE", "RED")

        if np.ndim(band) == 0:
            return str(band)
        return band

    def footprint_vertices_deg(self) -> np.ndarray:
        """Return closed PhotSat footprint vertices in detector coordinates."""
        return np.array(
            [
                [-self.half_width_projected_deg, -self.half_height_projected_deg],
                [self.half_width_projected_deg, -self.half_height_projected_deg],
                [self.half_width_projected_deg, self.half_height_projected_deg],
                [-self.half_width_projected_deg, self.half_height_projected_deg],
                [-self.half_width_projected_deg, -self.half_height_projected_deg],
            ],
            dtype=float,
        )

    def sector_table(self) -> list[dict[str, float | str]]:
        """Return sector rectangles for plotting and tabulation."""
        return [
            {
                "sector": "top_left",
                "band": "WIDE",
                "x_min_deg": -self.half_width_projected_deg,
                "x_max_deg": 0.0,
                "y_min_deg": 0.0,
                "y_max_deg": self.half_height_projected_deg,
            },
            {
                "sector": "top_right",
                "band": "RED",
                "x_min_deg": 0.0,
                "x_max_deg": self.half_width_projected_deg,
                "y_min_deg": 0.0,
                "y_max_deg": self.half_height_projected_deg,
            },
            {
                "sector": "bottom_left",
                "band": "RED",
                "x_min_deg": -self.half_width_projected_deg,
                "x_max_deg": 0.0,
                "y_min_deg": -self.half_height_projected_deg,
                "y_max_deg": 0.0,
            },
            {
                "sector": "bottom_right",
                "band": "WIDE",
                "x_min_deg": 0.0,
                "x_max_deg": self.half_width_projected_deg,
                "y_min_deg": -self.half_height_projected_deg,
                "y_max_deg": 0.0,
            },
        ]


def is_within_photsat_fov(
    target_ra_deg: float,
    target_dec_deg: float,
    pointing_ra_deg: float | np.ndarray,
    pointing_dec_deg: float | np.ndarray,
    roll_angle_deg: float = 0.0,
    valid_bands: tuple[str, ...] = ("WIDE", "RED"),
) -> bool | np.ndarray:
    """Return whether a target lies in the conservative PhotSat square FoV."""
    model = PhotSatFOV(
        roll_angle_deg=roll_angle_deg,
        valid_bands=valid_bands,
    )
    return model.contains(
        target_ra_deg=target_ra_deg,
        target_dec_deg=target_dec_deg,
        pointing_ra_deg=pointing_ra_deg,
        pointing_dec_deg=pointing_dec_deg,
    )
