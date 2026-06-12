"""Real-target observation-window and event-sampling diagnostics.

Module 14 uses these helpers to evaluate PhotSatFOV observation windows and
periodic-event sampling for canonical catalogue targets. The module is
intentionally limited to timing/window diagnostics: it does not simulate flux,
run a noise model, run BLS, or apply null thresholds.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from photsat.window import get_observation_times, summarize_observation_window

REQUIRED_CANONICAL_TARGET_COLUMNS = (
    "ra_deg",
    "dec_deg",
    "gaia_g_mag",
    "period_days",
    "duration_days",
    "depth_flux",
)

EVENT_COUNT_COLUMNS = (
    "n_in_event_points",
    "n_wide_in_event_points",
    "n_red_in_event_points",
    "fraction_in_event",
    "has_ge1_event_point",
    "has_ge3_event_points",
    "has_ge5_event_points",
)


def _empty_window() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": pd.Series(dtype="datetime64[ns]"),
            "photsat_band": pd.Series(dtype=str),
        }
    )


def _as_numeric_series(frame: pd.DataFrame, column: str) -> pd.Series:
    if column in frame.columns:
        return pd.to_numeric(frame[column], errors="coerce")
    return pd.Series(np.nan, index=frame.index)


def _sky_position_key(
    ra_deg: float,
    dec_deg: float,
    round_decimals: int,
) -> str:
    if not np.isfinite(ra_deg) or not np.isfinite(dec_deg):
        return "invalid_sky_position"
    rounded_ra = round(float(ra_deg), int(round_decimals))
    rounded_dec = round(float(dec_deg), int(round_decimals))
    return f"ra={rounded_ra:.{round_decimals}f}|dec={rounded_dec:.{round_decimals}f}"


def _add_sky_position_key(
    targets: pd.DataFrame,
    round_decimals: int,
) -> pd.DataFrame:
    output = targets.copy()
    output["sky_position_key"] = [
        _sky_position_key(ra, dec, round_decimals)
        for ra, dec in zip(output["ra_deg"], output["dec_deg"], strict=True)
    ]
    return output


def validate_canonical_targets(targets: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize canonical catalogue targets without dropping rows."""
    missing_columns = [
        column for column in REQUIRED_CANONICAL_TARGET_COLUMNS if column not in targets
    ]
    if missing_columns:
        raise ValueError(f"Missing required canonical target columns: {missing_columns}")

    if "target_id" not in targets.columns and "target_name" not in targets.columns:
        raise ValueError("targets must contain either target_id or target_name.")

    output = targets.copy().reset_index(drop=True)
    if "target_index" not in output.columns:
        output.insert(0, "target_index", np.arange(len(output), dtype=int))
    else:
        target_index = pd.to_numeric(
            output["target_index"],
            errors="coerce",
        )
        missing_index = target_index.isna()
        if missing_index.any():
            target_index.loc[missing_index] = np.arange(len(output))[missing_index]
        output["target_index"] = target_index.astype(int)

    if "target_id" not in output.columns:
        output["target_id"] = output["target_name"].fillna("").astype(str)
    if "target_name" not in output.columns:
        output["target_name"] = output["target_id"].fillna("").astype(str)

    empty_target_id = output["target_id"].fillna("").astype(str).str.strip().eq("")
    output.loc[empty_target_id, "target_id"] = (
        "target_" + output.loc[empty_target_id, "target_index"].astype(str)
    )

    for column in REQUIRED_CANONICAL_TARGET_COLUMNS:
        output[column] = pd.to_numeric(output[column], errors="coerce")

    return output


def make_unique_sky_positions(
    targets: pd.DataFrame,
    round_decimals: int = 8,
) -> pd.DataFrame:
    """Return one row per unique rounded RA/Dec position."""
    normalized = validate_canonical_targets(targets)
    normalized = _add_sky_position_key(normalized, round_decimals=round_decimals)

    grouped = (
        normalized.groupby("sky_position_key", dropna=False)
        .agg(
            ra_deg=("ra_deg", "first"),
            dec_deg=("dec_deg", "first"),
            n_targets_at_position=("target_index", "size"),
        )
        .reset_index()
    )
    grouped.insert(0, "sky_position_index", np.arange(len(grouped), dtype=int))

    return grouped


def compute_unique_position_windows(
    pointing: pd.DataFrame,
    unique_positions: pd.DataFrame,
    fov_model: object,
    progress: bool = False,
    progress_every: int = 50,
) -> dict[str, pd.DataFrame]:
    """Compute PhotSatFOV observation windows once per unique sky position."""
    required = {"sky_position_key", "ra_deg", "dec_deg"}
    missing = sorted(required - set(unique_positions.columns))
    if missing:
        raise ValueError(f"Missing unique position columns: {missing}")

    windows: dict[str, pd.DataFrame] = {}
    n_positions = len(unique_positions)
    for index, row in enumerate(unique_positions.itertuples(index=False), start=1):
        key = str(row.sky_position_key)
        ra_deg = float(row.ra_deg)
        dec_deg = float(row.dec_deg)
        if not np.isfinite(ra_deg) or not np.isfinite(dec_deg):
            windows[key] = _empty_window()
            continue
        windows[key] = get_observation_times(
            target_ra_deg=ra_deg,
            target_dec_deg=dec_deg,
            pointing=pointing,
            fov_model=fov_model,
        )
        if progress and (index % int(progress_every) == 0 or index == n_positions):
            print(f"Computed windows for {index}/{n_positions} unique positions")
    return windows


def summarize_unique_position_windows(
    unique_positions: pd.DataFrame,
    windows: Mapping[str, pd.DataFrame],
) -> pd.DataFrame:
    """Summarize observation windows for unique sky positions."""
    rows: list[dict[str, Any]] = []
    for position in unique_positions.itertuples(index=False):
        key = str(position.sky_position_key)
        window = windows.get(key, _empty_window())
        if "timestamp" not in window.columns:
            window = _empty_window()
        summary = summarize_observation_window(window)
        n_observations = int(summary["n_observations"])
        n_wide = int(summary.get("n_wide_observations", 0) or 0)
        n_red = int(summary.get("n_red_observations", 0) or 0)
        if n_observations > 0:
            wide_fraction = n_wide / n_observations
            red_fraction = n_red / n_observations
        else:
            wide_fraction = np.nan
            red_fraction = np.nan
        rows.append(
            {
                "sky_position_key": key,
                "ra_deg": float(position.ra_deg),
                "dec_deg": float(position.dec_deg),
                "n_targets_at_position": int(position.n_targets_at_position),
                **summary,
                "wide_fraction": wide_fraction,
                "red_fraction": red_fraction,
                "has_observations": n_observations > 0,
            }
        )
    return pd.DataFrame(rows)


def attach_window_summary_to_targets(
    targets: pd.DataFrame,
    unique_window_summary: pd.DataFrame,
    round_decimals: int = 8,
) -> pd.DataFrame:
    """Attach unique-position window summaries to target rows."""
    normalized = validate_canonical_targets(targets)
    normalized = _add_sky_position_key(normalized, round_decimals=round_decimals)
    summary = unique_window_summary.copy()
    return normalized.merge(
        summary.drop(columns=["ra_deg", "dec_deg"], errors="ignore"),
        on="sky_position_key",
        how="left",
        validate="many_to_one",
    )


def timestamp_days_from_window(
    window: pd.DataFrame,
    time_zero: str | pd.Timestamp,
) -> np.ndarray:
    """Return sorted timestamp days relative to ``time_zero``."""
    if window.empty:
        return np.array([], dtype=float)
    if "timestamp" not in window.columns:
        raise ValueError("window must contain a timestamp column.")

    timestamps = pd.to_datetime(window["timestamp"], errors="coerce")
    if timestamps.isna().any():
        raise ValueError("window contains invalid timestamps.")
    time_zero = pd.Timestamp(time_zero)
    values = ((timestamps - time_zero).dt.total_seconds() / 86400.0).to_numpy(
        dtype=float
    )
    values = values[np.isfinite(values)]
    return np.sort(values)


def _bands_from_window(window: pd.DataFrame) -> np.ndarray:
    if window.empty or "photsat_band" not in window.columns:
        return np.array([], dtype=str)
    if "timestamp" in window.columns:
        ordered = window.assign(
            timestamp=pd.to_datetime(window["timestamp"], errors="coerce")
        ).sort_values("timestamp")
    else:
        ordered = window
    return ordered["photsat_band"].fillna("").astype(str).to_numpy()


def event_counts_for_epoch(
    time_days: Sequence[float] | np.ndarray,
    bands: Sequence[str] | np.ndarray,
    period_days: float,
    duration_days: float,
    epoch_days: float,
) -> dict[str, Any]:
    """Count observations inside a periodic event window for one epoch."""
    time_days = np.asarray(time_days, dtype=float).reshape(-1)
    bands = np.asarray(bands, dtype=str).reshape(-1)
    if bands.size != time_days.size:
        if bands.size == 0 and time_days.size == 0:
            bands = np.array([], dtype=str)
        else:
            raise ValueError("bands must have the same length as time_days.")

    n_observations = int(time_days.size)
    if n_observations == 0:
        return {
            "n_observations": 0,
            "n_in_event_points": 0,
            "n_wide_in_event_points": 0,
            "n_red_in_event_points": 0,
            "fraction_in_event": 0.0,
            "has_ge1_event_point": False,
            "has_ge3_event_points": False,
            "has_ge5_event_points": False,
        }

    period_days = float(period_days)
    duration_days = float(duration_days)
    epoch_days = float(epoch_days)
    if (
        not np.isfinite(period_days)
        or period_days <= 0.0
        or not np.isfinite(duration_days)
        or duration_days <= 0.0
        or not np.isfinite(epoch_days)
    ):
        n_in_event = 0
        wide = 0
        red = 0
    else:
        offset = (
            (time_days - epoch_days + 0.5 * period_days) % period_days
        ) - 0.5 * period_days
        in_event = np.abs(offset) <= 0.5 * duration_days
        n_in_event = int(in_event.sum())
        wide = int(((bands == "WIDE") & in_event).sum())
        red = int(((bands == "RED") & in_event).sum())

    return {
        "n_observations": n_observations,
        "n_in_event_points": n_in_event,
        "n_wide_in_event_points": wide,
        "n_red_in_event_points": red,
        "fraction_in_event": n_in_event / n_observations if n_observations else 0.0,
        "has_ge1_event_point": n_in_event >= 1,
        "has_ge3_event_points": n_in_event >= 3,
        "has_ge5_event_points": n_in_event >= 5,
    }


def time_zero_to_julian_date(
    time_zero: str | pd.Timestamp,
) -> tuple[float, str]:
    """Return Julian date for a pandas-compatible timestamp."""
    timestamp = pd.Timestamp(time_zero)
    return float(timestamp.to_julian_date()), "pandas_julian_date"


def project_epoch_to_time_zero_days(
    epoch_raw_value: float,
    period_days: float,
    time_zero: str | pd.Timestamp,
) -> float:
    """Project a JD-like raw epoch to days relative to ``time_zero`` modulo period."""
    epoch_raw_value = float(epoch_raw_value) if pd.notna(epoch_raw_value) else np.nan
    period_days = float(period_days) if pd.notna(period_days) else np.nan
    if (
        not np.isfinite(epoch_raw_value)
        or not np.isfinite(period_days)
        or period_days <= 0.0
        or epoch_raw_value <= 2_000_000.0
    ):
        return float("nan")
    time_zero_jd, _ = time_zero_to_julian_date(time_zero)
    return float((epoch_raw_value - time_zero_jd) % period_days)


def evaluate_epoch_projected_event_sampling(
    targets: pd.DataFrame,
    windows_by_position: Mapping[str, pd.DataFrame],
    time_zero: str | pd.Timestamp,
    round_decimals: int = 8,
) -> pd.DataFrame:
    """Evaluate one epoch-projected event-sampling row per target."""
    normalized = validate_canonical_targets(targets)
    normalized = _add_sky_position_key(normalized, round_decimals=round_decimals)
    time_zero_jd, method = time_zero_to_julian_date(time_zero)
    rows: list[dict[str, Any]] = []

    for target in normalized.itertuples(index=False):
        key = str(target.sky_position_key)
        window = windows_by_position.get(key, _empty_window())
        time_days = timestamp_days_from_window(window, time_zero=time_zero)
        bands = _bands_from_window(window)
        epoch_raw_value = getattr(target, "epoch_raw_value", np.nan)
        epoch_days_relative = project_epoch_to_time_zero_days(
            epoch_raw_value=epoch_raw_value,
            period_days=float(target.period_days),
            time_zero=time_zero,
        )
        has_epoch = np.isfinite(epoch_days_relative)
        counts = event_counts_for_epoch(
            time_days=time_days,
            bands=bands,
            period_days=float(target.period_days),
            duration_days=float(target.duration_days),
            epoch_days=epoch_days_relative if has_epoch else np.nan,
        )
        rows.append(
            {
                "target_index": int(target.target_index),
                "target_id": str(target.target_id),
                "target_name": str(target.target_name),
                "sky_position_key": key,
                "period_days": float(target.period_days),
                "duration_days": float(target.duration_days),
                "epoch_raw_value": epoch_raw_value,
                "epoch_days_relative_to_time_zero": epoch_days_relative,
                "has_epoch_projected_sampling": bool(has_epoch),
                "time_zero_jd": time_zero_jd,
                "time_zero_jd_method": method,
                **counts,
            }
        )

    return pd.DataFrame(rows)


def _phase_counts(
    time_days: np.ndarray,
    period_days: float,
    duration_days: float,
    epoch_days: np.ndarray,
) -> np.ndarray:
    if time_days.size == 0:
        return np.zeros(epoch_days.size, dtype=int)
    offset = (
        (time_days[None, :] - epoch_days[:, None] + 0.5 * period_days) % period_days
    ) - 0.5 * period_days
    in_event = np.abs(offset) <= 0.5 * duration_days
    return in_event.sum(axis=1).astype(int)


def evaluate_phase_averaged_event_sampling(
    targets: pd.DataFrame,
    windows_by_position: Mapping[str, pd.DataFrame],
    n_random_phases: int,
    random_seed: int,
    thresholds: Sequence[int] = (1, 3, 5),
    round_decimals: int = 8,
    time_zero: str | pd.Timestamp = pd.Timestamp("2028-01-01 00:00:00"),
) -> pd.DataFrame:
    """Evaluate random-phase averaged event-sampling diagnostics per target."""
    normalized = validate_canonical_targets(targets)
    normalized = _add_sky_position_key(normalized, round_decimals=round_decimals)
    n_random_phases = int(n_random_phases)
    if n_random_phases <= 0:
        raise ValueError("n_random_phases must be positive.")
    rng = np.random.default_rng(int(random_seed))
    phase_fractions_by_target = rng.uniform(0.0, 1.0, size=(len(normalized), n_random_phases))

    rows: list[dict[str, Any]] = []
    for row_index, target in enumerate(normalized.itertuples(index=False)):
        key = str(target.sky_position_key)
        window = windows_by_position.get(key, _empty_window())
        time_days = timestamp_days_from_window(window, time_zero=time_zero)
        period_days = float(target.period_days)
        duration_days = float(target.duration_days)
        if (
            time_days.size == 0
            or not np.isfinite(period_days)
            or period_days <= 0.0
            or not np.isfinite(duration_days)
            or duration_days <= 0.0
        ):
            n_in_event = np.zeros(n_random_phases, dtype=int)
        else:
            epoch_days = phase_fractions_by_target[row_index] * period_days
            n_in_event = _phase_counts(
                time_days=time_days,
                period_days=period_days,
                duration_days=duration_days,
                epoch_days=epoch_days,
            )

        row: dict[str, Any] = {
            "target_index": int(target.target_index),
            "target_id": str(target.target_id),
            "target_name": str(target.target_name),
            "sky_position_key": key,
            "period_days": period_days,
            "duration_days": duration_days,
            "n_random_phases": n_random_phases,
            "random_seed": int(random_seed),
            "mean_n_in_event_points_random_phase": float(np.mean(n_in_event)),
            "median_n_in_event_points_random_phase": float(np.median(n_in_event)),
            "max_n_in_event_points_random_phase": int(np.max(n_in_event)),
        }
        for threshold in thresholds:
            threshold = int(threshold)
            column = (
                f"fraction_random_phases_with_ge{threshold}_event_point"
                if threshold == 1
                else f"fraction_random_phases_with_ge{threshold}_event_points"
            )
            row[column] = float(np.mean(n_in_event >= threshold))
        rows.append(row)

    return pd.DataFrame(rows)


def combine_target_sampling_summary(
    targets: pd.DataFrame,
    window_summary: pd.DataFrame,
    epoch_sampling: pd.DataFrame,
    phase_sampling: pd.DataFrame,
    round_decimals: int = 8,
) -> pd.DataFrame:
    """Combine target, window, epoch-projected, and phase-averaged summaries."""
    target_windows = attach_window_summary_to_targets(
        targets,
        unique_window_summary=window_summary,
        round_decimals=round_decimals,
    )
    epoch = epoch_sampling.copy().add_prefix("epoch_projected_")
    epoch = epoch.rename(columns={"epoch_projected_target_index": "target_index"})
    phase = phase_sampling.copy().add_prefix("phase_avg_")
    phase = phase.rename(columns={"phase_avg_target_index": "target_index"})
    summary = target_windows.merge(epoch, on="target_index", how="left", validate="one_to_one")
    summary = summary.merge(phase, on="target_index", how="left", validate="one_to_one")
    return summary


def rank_targets_by_sampling(summary_df: pd.DataFrame) -> pd.DataFrame:
    """Add diagnostic sampling-priority score and rank.

    This score is a transparent window/event-sampling priority diagnostic, not a
    detectability or detection probability.
    """
    output = summary_df.copy()
    epoch_ge1 = (
        output.get("epoch_projected_has_ge1_event_point", False)
        .fillna(False)
        .astype(bool)
        .astype(float)
        if "epoch_projected_has_ge1_event_point" in output
        else 0.0
    )
    phase_ge1 = pd.to_numeric(
        output.get("phase_avg_fraction_random_phases_with_ge1_event_point", 0.0),
        errors="coerce",
    ).fillna(0.0)
    phase_ge3 = pd.to_numeric(
        output.get("phase_avg_fraction_random_phases_with_ge3_event_points", 0.0),
        errors="coerce",
    ).fillna(0.0)
    n_observations = pd.to_numeric(output.get("n_observations", 0.0), errors="coerce").fillna(0.0)
    depth_flux = pd.to_numeric(output.get("depth_flux", 0.0), errors="coerce").fillna(0.0)
    gaia_g = pd.to_numeric(output.get("gaia_g_mag", np.nan), errors="coerce")
    faint_penalty = 0.05 * np.maximum(gaia_g.fillna(99.0) - 10.0, 0.0)
    output["sampling_priority_score"] = (
        3.0 * epoch_ge1
        + 2.0 * phase_ge1
        + 1.0 * phase_ge3
        + np.log10(1.0 + n_observations) / 4.0
        + np.minimum(depth_flux / 0.01, 1.0)
        - faint_penalty
    )
    output["sampling_rank"] = (
        output["sampling_priority_score"].rank(method="first", ascending=False).astype(int)
    )
    return output.sort_values("sampling_rank").reset_index(drop=True)


def safe_bool_sum(values: pd.Series) -> int:
    """Return count of truthy boolean-like values."""
    return int(values.fillna(False).astype(bool).sum())


__all__ = [
    "EVENT_COUNT_COLUMNS",
    "REQUIRED_CANONICAL_TARGET_COLUMNS",
    "attach_window_summary_to_targets",
    "combine_target_sampling_summary",
    "compute_unique_position_windows",
    "evaluate_epoch_projected_event_sampling",
    "evaluate_phase_averaged_event_sampling",
    "event_counts_for_epoch",
    "make_unique_sky_positions",
    "project_epoch_to_time_zero_days",
    "rank_targets_by_sampling",
    "safe_bool_sum",
    "summarize_unique_position_windows",
    "time_zero_to_julian_date",
    "timestamp_days_from_window",
    "validate_canonical_targets",
]
