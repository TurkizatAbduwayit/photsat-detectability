"""Sky-position sampling utilities for PhotSat observation windows."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from photsat.events import is_in_periodic_event, validate_periodic_event_parameters
from photsat.fov import PhotSatFOV
from photsat.window import get_observation_times, summarize_observation_window

SKY_POSITION_COLUMNS = ("sky_position_id", "ra_deg", "dec_deg")
SCIENCE_BANDS = ("WIDE", "RED")


def _as_nonempty_1d_float_array(
    values: Sequence[float] | np.ndarray,
    name: str,
) -> np.ndarray:
    """Return values as a non-empty one-dimensional finite float array."""
    array = np.asarray(values, dtype=float)

    if array.ndim == 0:
        array = array.reshape(1)

    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional.")

    if array.size == 0:
        raise ValueError(f"{name} must contain at least one value.")

    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values.")

    return array


def _validate_sky_positions(sky_positions: pd.DataFrame) -> pd.DataFrame:
    """Validate and return a normalized sky-position table."""
    missing_columns = sorted(set(SKY_POSITION_COLUMNS) - set(sky_positions.columns))
    if missing_columns:
        raise ValueError(f"Missing required sky-position columns: {missing_columns}")

    positions = sky_positions.loc[:, SKY_POSITION_COLUMNS].copy()
    positions["sky_position_id"] = positions["sky_position_id"].astype(str)
    positions["ra_deg"] = pd.to_numeric(positions["ra_deg"], errors="coerce")
    positions["dec_deg"] = pd.to_numeric(positions["dec_deg"], errors="coerce")

    if positions["sky_position_id"].str.strip().eq("").any():
        raise ValueError("sky_position_id values must be non-empty.")

    if positions["sky_position_id"].duplicated().any():
        raise ValueError("sky_position_id values must be unique.")

    if not np.all(np.isfinite(positions["ra_deg"])):
        raise ValueError("ra_deg values must be finite.")

    if not np.all(np.isfinite(positions["dec_deg"])):
        raise ValueError("dec_deg values must be finite.")

    if not positions["ra_deg"].between(0.0, 360.0, inclusive="left").all():
        raise ValueError("ra_deg values must satisfy 0 <= RA < 360 degrees.")

    if not positions["dec_deg"].between(-90.0, 90.0, inclusive="both").all():
        raise ValueError("dec_deg values must satisfy -90 <= Dec <= 90 degrees.")

    return positions.reset_index(drop=True)


def _time_days_from_window(observations: pd.DataFrame) -> np.ndarray:
    """Return observation times in days relative to the first day in the window."""
    if len(observations) == 0:
        return np.array([], dtype=float)

    if "timestamp" not in observations.columns:
        raise ValueError("observation windows must contain a 'timestamp' column.")

    timestamps = pd.to_datetime(observations["timestamp"], errors="coerce")
    if timestamps.isna().any():
        raise ValueError("observation windows contain invalid timestamps.")

    reference_time = timestamps.min().normalize()
    return ((timestamps - reference_time).dt.total_seconds() / 86400.0).to_numpy(
        dtype=float
    )


def make_sky_position_grid(
    ra_deg_values: Sequence[float] | np.ndarray,
    dec_deg_values: Sequence[float] | np.ndarray,
    position_id_prefix: str = "sky",
) -> pd.DataFrame:
    """Create a simple RA/Dec grid for sky-position sampling."""
    ra_values = _as_nonempty_1d_float_array(ra_deg_values, "ra_deg_values")
    dec_values = _as_nonempty_1d_float_array(dec_deg_values, "dec_deg_values")
    prefix = str(position_id_prefix).strip()

    if not prefix:
        raise ValueError("position_id_prefix must be a non-empty string.")

    if np.any((dec_values < -90.0) | (dec_values > 90.0)):
        raise ValueError("dec_deg_values must satisfy -90 <= Dec <= 90 degrees.")

    ra_values = np.mod(ra_values, 360.0)
    rows: list[dict[str, Any]] = []

    for ra_deg in ra_values:
        for dec_deg in dec_values:
            rows.append(
                {
                    "sky_position_id": f"{prefix}_{len(rows):03d}",
                    "ra_deg": float(ra_deg),
                    "dec_deg": float(dec_deg),
                }
            )

    return pd.DataFrame(rows, columns=SKY_POSITION_COLUMNS)


def compute_sky_position_windows(
    pointing: pd.DataFrame,
    sky_positions: pd.DataFrame,
    fov_model: object | None = None,
    progress: bool = False,
    progress_every: int = 10,
) -> dict[str, pd.DataFrame]:
    """Compute a PhotSat observation window for each sky position."""
    positions = _validate_sky_positions(sky_positions)

    if fov_model is None:
        fov_model = PhotSatFOV()

    if not hasattr(fov_model, "evaluate"):
        raise TypeError("fov_model must provide an evaluate(...) method.")

    progress_every = int(progress_every)
    if progress_every <= 0:
        raise ValueError("progress_every must be positive.")

    windows: dict[str, pd.DataFrame] = {}
    total = len(positions)

    for index, position in positions.iterrows():
        sky_position_id = str(position["sky_position_id"])
        windows[sky_position_id] = get_observation_times(
            target_ra_deg=float(position["ra_deg"]),
            target_dec_deg=float(position["dec_deg"]),
            pointing=pointing,
            fov_model=fov_model,
        )

        completed = index + 1
        if progress and (completed == total or completed % progress_every == 0):
            print(f"Computed {completed}/{total} sky-position windows")

    return windows


def summarize_sky_position_windows(
    sky_positions: pd.DataFrame,
    observation_windows: Mapping[str, pd.DataFrame],
) -> pd.DataFrame:
    """Summarize PhotSat observation windows for sampled sky positions."""
    positions = _validate_sky_positions(sky_positions)
    rows: list[dict[str, Any]] = []

    for position in positions.itertuples(index=False):
        sky_position_id = str(position.sky_position_id)
        window = observation_windows.get(sky_position_id)

        if window is None:
            raise ValueError(f"Missing observation window for {sky_position_id!r}.")

        if len(window) == 0:
            summary: dict[str, Any] = {
                "n_observations": 0,
                "start_time": pd.NaT,
                "end_time": pd.NaT,
                "n_unique_days": 0,
                "median_gap_days": np.nan,
                "min_gap_days": np.nan,
                "max_gap_days": np.nan,
                "min_angular_separation_deg": np.nan,
                "max_angular_separation_deg": np.nan,
                "fov_model_names": "",
                "n_wide_observations": 0,
                "n_red_observations": 0,
                "n_sector_boundary_observations": 0,
                "n_photsat_band_observations": 0,
                "max_abs_fov_x_deg": np.nan,
                "max_abs_fov_y_deg": np.nan,
            }
        else:
            summary = summarize_observation_window(window)

        n_observations = int(summary["n_observations"])
        n_wide = int(summary["n_wide_observations"])
        n_red = int(summary["n_red_observations"])

        if n_observations > 0:
            wide_fraction = n_wide / n_observations
            red_fraction = n_red / n_observations
            has_observations = True
        else:
            wide_fraction = np.nan
            red_fraction = np.nan
            has_observations = False

        rows.append(
            {
                "sky_position_id": sky_position_id,
                "ra_deg": float(position.ra_deg),
                "dec_deg": float(position.dec_deg),
                **summary,
                "wide_fraction": wide_fraction,
                "red_fraction": red_fraction,
                "has_observations": has_observations,
            }
        )

    return pd.DataFrame(rows)


def _make_epochs_for_period(
    period_days: float,
    epoch_days_values: Sequence[float] | np.ndarray | None,
    n_epoch_samples: int | None,
) -> tuple[np.ndarray, int]:
    """Return epochs and the epoch-sample count for one period."""
    if epoch_days_values is not None:
        epochs = _as_nonempty_1d_float_array(epoch_days_values, "epoch_days_values")
    else:
        if n_epoch_samples is None:
            raise ValueError("Pass either epoch_days_values or n_epoch_samples.")

        n_epoch_samples = int(n_epoch_samples)
        if n_epoch_samples <= 0:
            raise ValueError("n_epoch_samples must be positive.")

        epochs = np.linspace(0.0, period_days, n_epoch_samples, endpoint=False)

    return epochs, int(len(epochs))


def evaluate_sky_position_event_grid(
    sky_positions: pd.DataFrame,
    observation_windows: Mapping[str, pd.DataFrame],
    period_days_values: Sequence[float] | np.ndarray,
    duration_days_values: Sequence[float] | np.ndarray,
    epoch_days_values: Sequence[float] | np.ndarray | None = None,
    n_epoch_samples: int | None = None,
) -> pd.DataFrame:
    """Evaluate periodic-event sampling over sky positions and event parameters."""
    if epoch_days_values is not None and n_epoch_samples is not None:
        raise ValueError("Pass either epoch_days_values or n_epoch_samples, not both.")

    if epoch_days_values is None and n_epoch_samples is None:
        raise ValueError("Pass either epoch_days_values or n_epoch_samples.")

    positions = _validate_sky_positions(sky_positions)
    periods = _as_nonempty_1d_float_array(period_days_values, "period_days_values")
    durations = _as_nonempty_1d_float_array(
        duration_days_values,
        "duration_days_values",
    )

    rows: list[dict[str, Any]] = []

    for period_days in periods:
        for duration_days in durations:
            period_days, duration_days = validate_periodic_event_parameters(
                period_days=float(period_days),
                duration_days=float(duration_days),
            )
            epochs, n_epochs = _make_epochs_for_period(
                period_days=period_days,
                epoch_days_values=epoch_days_values,
                n_epoch_samples=n_epoch_samples,
            )

            for position in positions.itertuples(index=False):
                sky_position_id = str(position.sky_position_id)
                window = observation_windows.get(sky_position_id)
                if window is None:
                    raise ValueError(
                        f"Missing observation window for {sky_position_id!r}."
                    )

                time_days = _time_days_from_window(window)
                n_observations = int(len(window))
                bands = (
                    window["photsat_band"].astype(str).to_numpy()
                    if "photsat_band" in window.columns
                    else np.array([], dtype=str)
                )

                for epoch_days in epochs:
                    in_event = is_in_periodic_event(
                        time_days=time_days,
                        period_days=period_days,
                        epoch_days=float(epoch_days),
                        duration_days=duration_days,
                    )
                    n_in_event = int(in_event.sum())
                    n_out_event = int(n_observations - n_in_event)
                    wide_in_event = int(((bands == "WIDE") & in_event).sum())
                    red_in_event = int(((bands == "RED") & in_event).sum())
                    fraction_in_event = (
                        n_in_event / n_observations if n_observations > 0 else np.nan
                    )

                    rows.append(
                        {
                            "sky_position_id": sky_position_id,
                            "ra_deg": float(position.ra_deg),
                            "dec_deg": float(position.dec_deg),
                            "period_days": period_days,
                            "duration_days": duration_days,
                            "epoch_days": float(epoch_days),
                            "n_epoch_samples": n_epochs,
                            "n_observations": n_observations,
                            "n_in_event_points": n_in_event,
                            "n_out_event_points": n_out_event,
                            "n_wide_in_event_points": wide_in_event,
                            "n_red_in_event_points": red_in_event,
                            "fraction_in_event": fraction_in_event,
                            "has_event_points": n_in_event > 0,
                            "has_at_least_3_event_points": n_in_event >= 3,
                            "has_at_least_5_event_points": n_in_event >= 5,
                        }
                    )

    return pd.DataFrame(rows)


def summarize_sky_position_event_grid(event_grid: pd.DataFrame) -> pd.DataFrame:
    """Aggregate epoch-level event sampling by sky position, period, and duration."""
    if event_grid.empty:
        raise ValueError("event_grid must contain at least one row.")

    required_columns = {
        "sky_position_id",
        "ra_deg",
        "dec_deg",
        "period_days",
        "duration_days",
        "n_epoch_samples",
        "n_observations",
        "n_in_event_points",
        "n_wide_in_event_points",
        "n_red_in_event_points",
        "fraction_in_event",
    }
    missing_columns = sorted(required_columns - set(event_grid.columns))
    if missing_columns:
        raise ValueError(f"Missing required event-grid columns: {missing_columns}")

    working = event_grid.copy()
    for column in (
        "n_in_event_points",
        "n_wide_in_event_points",
        "n_red_in_event_points",
        "fraction_in_event",
    ):
        working[column] = pd.to_numeric(working[column], errors="coerce")

    working["_ge1"] = working["n_in_event_points"] >= 1
    working["_ge3"] = working["n_in_event_points"] >= 3
    working["_ge5"] = working["n_in_event_points"] >= 5

    group_columns = [
        "sky_position_id",
        "ra_deg",
        "dec_deg",
        "period_days",
        "duration_days",
    ]
    summary = (
        working.groupby(group_columns, dropna=False)
        .agg(
            n_epoch_samples=("n_epoch_samples", "first"),
            n_observations=("n_observations", "first"),
            mean_n_in_event_points=("n_in_event_points", "mean"),
            median_n_in_event_points=("n_in_event_points", "median"),
            min_n_in_event_points=("n_in_event_points", "min"),
            max_n_in_event_points=("n_in_event_points", "max"),
            mean_n_wide_in_event_points=("n_wide_in_event_points", "mean"),
            mean_n_red_in_event_points=("n_red_in_event_points", "mean"),
            fraction_epochs_with_ge1_event_point=("_ge1", "mean"),
            fraction_epochs_with_ge3_event_points=("_ge3", "mean"),
            fraction_epochs_with_ge5_event_points=("_ge5", "mean"),
            mean_fraction_in_event=("fraction_in_event", "mean"),
        )
        .reset_index()
    )

    return summary.sort_values(group_columns).reset_index(drop=True)


def _select_first_valid_index(
    frame: pd.DataFrame,
    column: str,
    ascending: bool,
) -> int | None:
    """Return the first sorted index with a finite value in a column."""
    candidates = frame.loc[pd.to_numeric(frame[column], errors="coerce").notna()]
    if candidates.empty:
        return None

    return int(candidates.sort_values(column, ascending=ascending).index[0])


def select_representative_sky_positions(
    window_summary: pd.DataFrame,
    max_positions: int = 7,
    include_position_ids: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Select a small deterministic set of representative sky positions."""
    if window_summary.empty:
        raise ValueError("window_summary must contain at least one row.")

    summary = _validate_sky_positions(window_summary).merge(
        window_summary.drop(columns=["ra_deg", "dec_deg"]),
        on="sky_position_id",
        how="left",
    )

    max_positions = int(max_positions)
    if max_positions <= 0:
        raise ValueError("max_positions must be positive.")

    selected: dict[str, dict[str, Any]] = {}

    def add_position(row_index: int | None, reason: str) -> None:
        if row_index is None:
            return

        row = summary.loc[row_index]
        sky_position_id = str(row["sky_position_id"])
        if sky_position_id in selected:
            selected[sky_position_id]["representative_reason"].append(reason)
            return

        if len(selected) >= max_positions:
            return

        selected[sky_position_id] = {
            "row_index": row_index,
            "representative_reason": [reason],
        }

    include_position_ids = include_position_ids or []
    for sky_position_id in include_position_ids:
        matches = summary.index[summary["sky_position_id"] == str(sky_position_id)]
        if len(matches) > 0:
            add_position(int(matches[0]), "included reference")

    add_position(
        _select_first_valid_index(summary, "n_observations", ascending=False),
        "high coverage",
    )

    observed = summary.loc[summary["n_observations"].fillna(0).astype(float) > 0]
    low_coverage_source = observed if not observed.empty else summary
    add_position(
        _select_first_valid_index(
            low_coverage_source,
            "n_observations",
            ascending=True,
        ),
        "low coverage",
    )

    n_observations = pd.to_numeric(summary["n_observations"], errors="coerce")
    finite_n_observations = n_observations.dropna()
    if not finite_n_observations.empty:
        median_n_observations = float(finite_n_observations.median())
        median_index = int(
            (n_observations - median_n_observations).abs().sort_values().index[0]
        )
        add_position(median_index, "median coverage")

    add_position(
        _select_first_valid_index(summary, "max_gap_days", ascending=False),
        "largest max gap",
    )
    add_position(
        _select_first_valid_index(summary, "wide_fraction", ascending=False),
        "highest WIDE fraction",
    )
    add_position(
        _select_first_valid_index(summary, "red_fraction", ascending=False),
        "highest RED fraction",
    )

    rows = []
    for selection in selected.values():
        row = summary.loc[int(selection["row_index"])].to_dict()
        reasons = selection["representative_reason"]
        row["representative_reason"] = "; ".join(dict.fromkeys(reasons))
        rows.append(row)

    return pd.DataFrame(rows).reset_index(drop=True)
