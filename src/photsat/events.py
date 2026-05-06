"""Periodic event-window utilities for PhotSat time sampling.

This module is intentionally photometry-free. It only answers whether the
PhotSat observation timestamps sample periodic events such as exoplanet
transits or eclipsing-binary eclipses.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


def _as_1d_float_array(values: Sequence[float] | np.ndarray) -> np.ndarray:
    """Return input values as a one-dimensional float array."""
    array = np.asarray(values, dtype=float)

    if array.ndim == 0:
        array = array.reshape(1)

    if array.ndim != 1:
        raise ValueError("time values must be a one-dimensional array.")

    if not np.all(np.isfinite(array)):
        raise ValueError("time values must be finite.")

    return array


def validate_periodic_event_parameters(
    period_days: float,
    duration_days: float,
) -> tuple[float, float]:
    """Validate and return period and duration as floats."""
    period_days = float(period_days)
    duration_days = float(duration_days)

    if not np.isfinite(period_days) or period_days <= 0.0:
        raise ValueError("period_days must be a finite positive number.")

    if not np.isfinite(duration_days) or duration_days <= 0.0:
        raise ValueError("duration_days must be a finite positive number.")

    if duration_days >= period_days:
        raise ValueError("duration_days must be shorter than period_days.")

    return period_days, duration_days


def phase_fold_time_days(
    time_days: Sequence[float] | np.ndarray,
    period_days: float,
    epoch_days: float = 0.0,
) -> np.ndarray:
    """Fold observation times onto orbital phase in the interval [0, 1)."""
    time_days = _as_1d_float_array(time_days)
    period_days = float(period_days)
    epoch_days = float(epoch_days)

    if not np.isfinite(period_days) or period_days <= 0.0:
        raise ValueError("period_days must be a finite positive number.")

    if not np.isfinite(epoch_days):
        raise ValueError("epoch_days must be finite.")

    return ((time_days - epoch_days) / period_days) % 1.0


def time_to_nearest_event_center_days(
    time_days: Sequence[float] | np.ndarray,
    period_days: float,
    epoch_days: float = 0.0,
) -> np.ndarray:
    """Return signed time offset to the nearest periodic event center.

    Event centers occur at ``epoch_days + k * period_days`` for integer k.
    The returned values lie in the interval [-period_days / 2, period_days / 2).
    """
    time_days = _as_1d_float_array(time_days)
    period_days = float(period_days)
    epoch_days = float(epoch_days)

    if not np.isfinite(period_days) or period_days <= 0.0:
        raise ValueError("period_days must be a finite positive number.")

    if not np.isfinite(epoch_days):
        raise ValueError("epoch_days must be finite.")

    return (
        time_days - epoch_days + 0.5 * period_days
    ) % period_days - 0.5 * period_days


def is_in_periodic_event(
    time_days: Sequence[float] | np.ndarray,
    period_days: float,
    epoch_days: float,
    duration_days: float,
) -> np.ndarray:
    """Return a mask selecting observations inside a periodic event."""
    period_days, duration_days = validate_periodic_event_parameters(
        period_days,
        duration_days,
    )
    offsets = time_to_nearest_event_center_days(
        time_days,
        period_days=period_days,
        epoch_days=epoch_days,
    )

    return np.abs(offsets) <= 0.5 * duration_days


def periodic_event_sampling_table(
    time_days: Sequence[float] | np.ndarray,
    period_days: float,
    epoch_days: float,
    duration_days: float,
) -> pd.DataFrame:
    """Return per-observation sampling diagnostics for a periodic event."""
    time_days = _as_1d_float_array(time_days)
    period_days, duration_days = validate_periodic_event_parameters(
        period_days,
        duration_days,
    )
    epoch_days = float(epoch_days)

    if not np.isfinite(epoch_days):
        raise ValueError("epoch_days must be finite.")

    offsets = time_to_nearest_event_center_days(
        time_days,
        period_days=period_days,
        epoch_days=epoch_days,
    )
    phases = phase_fold_time_days(
        time_days,
        period_days=period_days,
        epoch_days=epoch_days,
    )
    in_event = np.abs(offsets) <= 0.5 * duration_days
    nearest_event_index = np.rint((time_days - epoch_days) / period_days).astype(int)

    return pd.DataFrame(
        {
            "time_day": time_days,
            "phase": phases,
            "time_to_nearest_event_center_days": offsets,
            "nearest_event_index": nearest_event_index,
            "in_event": in_event,
        }
    )


def summarize_periodic_event_sampling(
    time_days: Sequence[float] | np.ndarray,
    period_days: float,
    epoch_days: float,
    duration_days: float,
) -> dict[str, object]:
    """Summarize how PhotSat timestamps sample a periodic event."""
    table = periodic_event_sampling_table(
        time_days=time_days,
        period_days=period_days,
        epoch_days=epoch_days,
        duration_days=duration_days,
    )
    in_event = table.loc[table["in_event"]]
    event_counts = in_event.groupby("nearest_event_index").size()

    return {
        "period_days": float(period_days),
        "epoch_days": float(epoch_days),
        "duration_days": float(duration_days),
        "n_observations": int(len(table)),
        "n_in_event_points": int(len(in_event)),
        "n_sampled_events": int(len(event_counts)),
        "max_points_in_single_event": (
            int(event_counts.max()) if len(event_counts) > 0 else 0
        ),
        "min_points_in_sampled_event": (
            int(event_counts.min()) if len(event_counts) > 0 else 0
        ),
        "sampled_event_indices": event_counts.index.astype(int).tolist(),
    }


def evaluate_epoch_grid(
    time_days: Sequence[float] | np.ndarray,
    period_days: float,
    duration_days: float,
    n_epochs: int = 200,
    min_in_event_points: int = 1,
    min_sampled_events: int = 1,
) -> pd.DataFrame:
    """Evaluate event catch statistics over an evenly spaced epoch grid."""
    time_days = _as_1d_float_array(time_days)
    period_days, duration_days = validate_periodic_event_parameters(
        period_days,
        duration_days,
    )

    if n_epochs <= 0:
        raise ValueError("n_epochs must be positive.")

    if min_in_event_points <= 0:
        raise ValueError("min_in_event_points must be positive.")

    if min_sampled_events <= 0:
        raise ValueError("min_sampled_events must be positive.")

    rows = []
    epochs = np.linspace(0.0, period_days, int(n_epochs), endpoint=False)

    for epoch_days in epochs:
        summary = summarize_periodic_event_sampling(
            time_days=time_days,
            period_days=period_days,
            epoch_days=float(epoch_days),
            duration_days=duration_days,
        )
        caught = (
            summary["n_in_event_points"] >= min_in_event_points
            and summary["n_sampled_events"] >= min_sampled_events
        )
        rows.append(
            {
                "period_days": period_days,
                "duration_days": duration_days,
                "epoch_days": float(epoch_days),
                "n_in_event_points": summary["n_in_event_points"],
                "n_sampled_events": summary["n_sampled_events"],
                "caught": bool(caught),
            }
        )

    return pd.DataFrame(rows)
