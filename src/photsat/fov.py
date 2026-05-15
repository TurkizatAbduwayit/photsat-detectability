"""PhotSat field-of-view geometry utilities."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from photsat.coordinates import angular_separation_deg

ArrayLikeFloat = float | np.ndarray
PHOTSAT_SUPPORTED_BANDS = ("WIDE", "RED")
PHOTSAT_BOUNDARY_POLICIES = ("assign", "boundary", "exclude")

""""If the target star happens to fall on the WIDE/RED sector boundary, 
how do we handle it? Assign means to forcibly assign it to WIDE/RED, 
boundary means to mark it as falling on the boundary but still use the data, 
and exclude means to not use the point on the boundary for 
main scientific calculations."""

def _maybe_scalar(value: Any) -> Any:
    """Return a Python scalar for zero-dimensional arrays."""
    array = np.asarray(value)

    if array.ndim == 0:
        return array.item()

    return value


def _angular_half_width_to_projected_deg(half_angle_deg: float) -> float:
    """Convert angular half-width to gnomonic projected half-width."""
    return float(np.rad2deg(np.tan(np.deg2rad(half_angle_deg))))


def _is_sector_boundary(
    fov_x_deg: ArrayLikeFloat,
    fov_y_deg: ArrayLikeFloat,
) -> bool | np.ndarray:
    """Return whether a detector offset lies on a WIDE/RED sector boundary."""
    x = np.asarray(fov_x_deg, dtype=float)
    y = np.asarray(fov_y_deg, dtype=float)
    boundary = (x == 0.0) | (y == 0.0)

    return _maybe_scalar(boundary)


def _wrap_delta_ra_deg(
    target_ra_deg: ArrayLikeFloat,
    pointing_ra_deg: ArrayLikeFloat,
) -> float | np.ndarray:
    """Return target-minus-pointing RA difference in [-180, 180) degrees."""
    delta = (np.asarray(target_ra_deg) - np.asarray(pointing_ra_deg) + 180.0) % 360.0
    delta = delta - 180.0

    return _maybe_scalar(delta)


def sky_offsets_deg(
    target_ra_deg: ArrayLikeFloat,
    target_dec_deg: ArrayLikeFloat,
    pointing_ra_deg: ArrayLikeFloat,
    pointing_dec_deg: ArrayLikeFloat,
) -> tuple[float | np.ndarray, float | np.ndarray]:
    """Project target coordinates onto the local tangent plane of a pointing.

    Positive x points approximately toward increasing RA/east. Positive y points
    approximately toward increasing Dec/north.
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

    return _maybe_scalar(x_deg), _maybe_scalar(y_deg)


def rotate_offsets_deg(
    x_offset_deg: ArrayLikeFloat,
    y_offset_deg: ArrayLikeFloat,
    roll_angle_deg: float = 0.0,
) -> tuple[float | np.ndarray, float | np.ndarray]:
    """Rotate sky-plane offsets into detector-aligned coordinates.

    For roll_angle_deg = 0, detector x is aligned with sky east and detector y
    is aligned with sky north. Positive roll rotates detector +x
    counter-clockwise on the sky, so sky offsets are rotated by -roll into
    detector coordinates.
    """
    x = np.asarray(x_offset_deg, dtype=float)
    y = np.asarray(y_offset_deg, dtype=float)
    theta = np.deg2rad(float(roll_angle_deg))

    x_detector = x * np.cos(theta) + y * np.sin(theta)
    y_detector = -x * np.sin(theta) + y * np.cos(theta)

    return _maybe_scalar(x_detector), _maybe_scalar(y_detector)


@dataclass(frozen=True)
class PhotSatFOV:
    """Conservative PhotSat 8 deg x 8 deg WIDE/RED FoV model.

    ``boundary_policy`` controls exact hits on the WIDE/RED quadrant axes:

    - ``"exclude"`` labels them ``BOUNDARY`` and excludes them from selected
      observations. This is the default conservative science policy.
    - ``"boundary"`` keeps them in full-FoV selections and labels them
      ``BOUNDARY``. Downstream band-specific photometry must handle that label.
    - ``"assign"`` deterministically assigns them to WIDE/RED using the
      historical right/top convention.
    """

    full_width_deg: float = 8.0
    full_height_deg: float = 8.0
    roll_angle_deg: float = 0.0
    valid_bands: tuple[str, ...] = field(default_factory=lambda: ("WIDE", "RED"))
    boundary_policy: str = "exclude"
    name: str = "photsat_square"

    def __post_init__(self) -> None:
        if not np.isfinite(self.full_width_deg) or self.full_width_deg <= 0.0:
            raise ValueError("full_width_deg must be finite and positive.")
        if not np.isfinite(self.full_height_deg) or self.full_height_deg <= 0.0:
            raise ValueError("full_height_deg must be finite and positive.")
        if not np.isfinite(self.roll_angle_deg):
            raise ValueError("roll_angle_deg must be finite.")

        normalized_bands = tuple(str(band).strip().upper() for band in self.valid_bands)
        invalid_bands = set(normalized_bands) - set(PHOTSAT_SUPPORTED_BANDS)
        boundary_policy = str(self.boundary_policy).strip().lower()

        if invalid_bands:
            raise ValueError(f"Unsupported PhotSat band(s): {sorted(invalid_bands)}")
        if not normalized_bands:
            raise ValueError("valid_bands must contain at least one band.")
        if boundary_policy not in PHOTSAT_BOUNDARY_POLICIES:
            raise ValueError(
                "boundary_policy must be one of "
                f"{', '.join(repr(item) for item in PHOTSAT_BOUNDARY_POLICIES)}."
            )

        object.__setattr__(self, "valid_bands", normalized_bands)
        object.__setattr__(self, "boundary_policy", boundary_policy)

    @property
    def half_width_deg(self) -> float:
        """Half-width of the PhotSat footprint in angular degrees."""
        return self.full_width_deg / 2.0

    @property
    def half_height_deg(self) -> float:
        """Half-height of the PhotSat footprint in angular degrees."""
        return self.full_height_deg / 2.0

    @property
    def half_width_projected_deg(self) -> float:
        """Half-width of the PhotSat footprint in projected degrees."""
        return _angular_half_width_to_projected_deg(self.half_width_deg)

    @property
    def half_height_projected_deg(self) -> float:
        """Half-height of the PhotSat footprint in projected degrees."""
        return _angular_half_width_to_projected_deg(self.half_height_deg)

    @property
    def sector_width_deg(self) -> float:
        """Angular width of one WIDE/RED quadrant sector."""
        return self.full_width_deg / 2.0

    @property
    def sector_height_deg(self) -> float:
        """Angular height of one WIDE/RED quadrant sector."""
        return self.full_height_deg / 2.0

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
        """Return True where the target is inside the selected PhotSat bands."""
        return self.evaluate(
            target_ra_deg=target_ra_deg,
            target_dec_deg=target_dec_deg,
            pointing_ra_deg=pointing_ra_deg,
            pointing_dec_deg=pointing_dec_deg,
        )["in_fov"]

    def evaluate(
        self,
        target_ra_deg: float,
        target_dec_deg: float,
        pointing_ra_deg: float | np.ndarray,
        pointing_dec_deg: float | np.ndarray,
    ) -> dict[str, Any]:
        """Return FoV containment and diagnostic quantities."""
        target_offset_x_deg, target_offset_y_deg = sky_offsets_deg(
            target_ra_deg=target_ra_deg,
            target_dec_deg=target_dec_deg,
            pointing_ra_deg=pointing_ra_deg,
            pointing_dec_deg=pointing_dec_deg,
        )
        fov_x_deg, fov_y_deg = rotate_offsets_deg(
            x_offset_deg=target_offset_x_deg,
            y_offset_deg=target_offset_y_deg,
            roll_angle_deg=self.roll_angle_deg,
        )
        angular_separation = angular_separation_deg(
            target_ra_deg,
            target_dec_deg,
            pointing_ra_deg,
            pointing_dec_deg,
        )

        fov_x = np.asarray(fov_x_deg, dtype=float)
        fov_y = np.asarray(fov_y_deg, dtype=float)
        separation = np.asarray(angular_separation, dtype=float)

        in_square = (
            (np.abs(fov_x) <= self.half_width_projected_deg)
            & (np.abs(fov_y) <= self.half_height_projected_deg)
            & (separation <= self.half_diagonal_deg)
        )

        band = self.band_from_detector_offsets(
            fov_x_deg=fov_x_deg,
            fov_y_deg=fov_y_deg,
        )
        sector_boundary = np.asarray(
            _is_sector_boundary(fov_x_deg=fov_x_deg, fov_y_deg=fov_y_deg),
            dtype=bool,
        )
        band_array = np.asarray(band, dtype=object)
        selected_band = np.isin(band_array, self.valid_bands)

        include_boundary = (
            (self.boundary_policy == "boundary")
            & sector_boundary
            & (set(self.valid_bands) == set(PHOTSAT_SUPPORTED_BANDS))
        )
        in_fov = in_square & selected_band
        in_fov = in_fov | (in_square & include_boundary)
        photsat_band = np.where(in_square, band_array, "OUT")
        is_sector_boundary = in_square & sector_boundary

        return {
            "in_fov": _maybe_scalar(in_fov),
            "target_offset_x_deg": target_offset_x_deg,
            "target_offset_y_deg": target_offset_y_deg,
            "fov_x_deg": fov_x_deg,
            "fov_y_deg": fov_y_deg,
            "angular_separation_deg": angular_separation,
            "photsat_band": _maybe_scalar(photsat_band),
            "is_sector_boundary": _maybe_scalar(is_sector_boundary),
            "boundary_policy": self.boundary_policy,
            "fov_model_name": self.name,
        }

    def band_from_detector_offsets(
        self,
        fov_x_deg: ArrayLikeFloat,
        fov_y_deg: ArrayLikeFloat,
    ) -> str | np.ndarray:
        """Assign WIDE/RED quadrant labels from detector-aligned offsets.

        Top-left and bottom-right are WIDE. Top-right and bottom-left are RED.
        With zero roll, top means positive detector y and right means positive
        detector x. Exact quadrant-boundary handling is controlled by
        ``boundary_policy``.
        """
        x = np.asarray(fov_x_deg, dtype=float)
        y = np.asarray(fov_y_deg, dtype=float)

        is_wide = ((x < 0.0) & (y >= 0.0)) | ((x >= 0.0) & (y < 0.0))
        band = np.where(is_wide, "WIDE", "RED")
        boundary = np.asarray(
            _is_sector_boundary(fov_x_deg=fov_x_deg, fov_y_deg=fov_y_deg),
            dtype=bool,
        )

        if self.boundary_policy in {"boundary", "exclude"}:
            band = np.where(boundary, "BOUNDARY", band)

        return _maybe_scalar(band)

    def footprint_vertices_deg(self) -> np.ndarray:
        """Return closed footprint vertices in detector coordinates."""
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
        """Return WIDE/RED quadrant rectangles for plotting and tabulation."""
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
    boundary_policy: str = "exclude",
) -> bool | np.ndarray:
    """Return whether a target lies in the PhotSat square FoV."""
    model = PhotSatFOV(
        roll_angle_deg=roll_angle_deg,
        valid_bands=valid_bands,
        boundary_policy=boundary_policy,
    )
    return model.contains(
        target_ra_deg=target_ra_deg,
        target_dec_deg=target_dec_deg,
        pointing_ra_deg=pointing_ra_deg,
        pointing_dec_deg=pointing_dec_deg,
    )
