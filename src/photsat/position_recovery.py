"""Representative-position injection-recovery utilities."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from photsat.injection_recovery import (
    BLS_RESULT_COLUMNS,
    LIGHT_CURVE_SUMMARY_COLUMNS,
    TRIAL_PARAMETER_COLUMNS,
    estimate_recovery_depth_threshold,
    expand_parameter_grid,
    run_injection_recovery_grid,
    summarize_recovery_grid,
)
from photsat.sky_sampling import compute_sky_position_windows
from photsat.window import get_observation_times

POSITION_COLUMNS = ("sky_position_id", "ra_deg", "dec_deg")
POSITION_TRIAL_ID_COLUMN = "position_trial_id"
BASE_TRIAL_ID_COLUMN = "base_trial_id"
STATUS_COLUMNS = ("trial_status", "error_message")


def _validate_required_columns(
    frame: pd.DataFrame,
    required_columns: Sequence[str],
    frame_name: str,
) -> None:
    """Validate that a dataframe contains required columns."""
    missing_columns = sorted(set(required_columns) - set(frame.columns))
    if missing_columns:
        raise ValueError(f"Missing required {frame_name} column(s): {missing_columns}")


def _position_metadata_columns(representative_positions: pd.DataFrame) -> list[str]:
    """Return position metadata columns to keep in position-trial results."""
    return [column for column in representative_positions.columns if column != "index"]


def _trial_placeholder_columns() -> list[str]:
    """Return placeholder output columns from Module 9 summaries and BLS."""
    return [*LIGHT_CURVE_SUMMARY_COLUMNS, *BLS_RESULT_COLUMNS]


def _empty_result_values(
    n_observations: int,
    trial_status: str,
    error_message: str,
) -> dict[str, Any]:
    """Return Module 9-style placeholder values for a trial that did not run."""
    result: dict[str, Any] = {
        "n_observations": int(n_observations),
        "n_in_event_points": 0,
        "n_out_event_points": int(n_observations),
        "n_wide_in_event_points": 0,
        "n_red_in_event_points": 0,
        "median_sigma_flux_fraction": np.nan,
        "effective_sigma_flux_fraction": np.nan,
        "expected_event_snr": 0.0,
        "best_period_days": np.nan,
        "best_duration_days": np.nan,
        "best_transit_time_days": np.nan,
        "best_depth_flux": np.nan,
        "best_power": np.nan,
        "best_power_sde": np.nan,
        "best_depth_snr": np.nan,
        "period_fractional_error": np.nan,
        "period_recovered_within_tolerance": False,
        "trial_status": trial_status,
        "error_message": error_message,
    }

    for column in _trial_placeholder_columns():
        result.setdefault(column, np.nan)

    return result


def build_position_trial_grid(
    representative_positions: pd.DataFrame,
    trial_grid: pd.DataFrame,
) -> pd.DataFrame:
    """Combine representative positions with a base injection-recovery grid."""
    _validate_required_columns(
        representative_positions,
        POSITION_COLUMNS,
        "representative_positions",
    )
    _validate_required_columns(trial_grid, TRIAL_PARAMETER_COLUMNS, "trial_grid")

    positions = representative_positions.copy().reset_index(drop=True)
    if "n_observations" in positions.columns:
        positions = positions.rename(
            columns={"n_observations": "n_observations_window"}
        )
    trials = trial_grid.copy().reset_index(drop=True)

    if positions["sky_position_id"].astype(str).str.strip().eq("").any():
        raise ValueError("sky_position_id values must be non-empty.")

    if positions["sky_position_id"].duplicated().any():
        raise ValueError("sky_position_id values must be unique.")

    if trials.empty:
        raise ValueError("trial_grid must contain at least one row.")

    position_columns = _position_metadata_columns(positions)
    rows: list[dict[str, Any]] = []
    trial_id = 0

    for _, position in positions.iterrows():
        position_metadata = {column: position[column] for column in position_columns}
        for _, trial in trials.iterrows():
            base_trial_id = int(trial["trial_id"])
            row = {
                POSITION_TRIAL_ID_COLUMN: trial_id,
                **position_metadata,
                BASE_TRIAL_ID_COLUMN: base_trial_id,
                **trial.to_dict(),
                "trial_id": trial_id,
            }
            rows.append(row)
            trial_id += 1

    output = pd.DataFrame(rows)
    ordered_columns = [
        POSITION_TRIAL_ID_COLUMN,
        *position_columns,
        BASE_TRIAL_ID_COLUMN,
        *TRIAL_PARAMETER_COLUMNS,
    ]
    remaining_columns = [
        column for column in output.columns if column not in ordered_columns
    ]

    return output.loc[:, [*ordered_columns, *remaining_columns]]


def make_empty_position_trial_results(
    trials: pd.DataFrame,
    trial_status: str,
    error_message: str = "",
    n_observations: int = 0,
) -> pd.DataFrame:
    """Create placeholder position-trial rows for skipped or failed positions."""
    rows = []
    for _, trial in trials.iterrows():
        row = trial.to_dict()
        row.update(
            _empty_result_values(
                n_observations=n_observations,
                trial_status=trial_status,
                error_message=error_message,
            )
        )
        rows.append(row)

    return pd.DataFrame(rows)


def run_position_injection_recovery_grid(
    observation_windows: Mapping[str, pd.DataFrame],
    position_trial_grid: pd.DataFrame,
    periods: Sequence[float] | np.ndarray | None = None,
    durations: Sequence[float] | np.ndarray | None = None,
    min_period_days: float = 1.0,
    max_period_days: float = 90.0,
    n_periods: int = 800,
    period_grid_spacing: str = "linear",
    min_duration_days: float = 0.05,
    max_duration_days: float = 0.5,
    n_durations: int = 5,
    duration_grid_spacing: str = "linear",
    objective: str = "snr",
    method: str = "fast",
    oversample: int = 10,
    tolerance_fraction: float = 0.02,
    allowed_alias_factors: Sequence[float] | np.ndarray = (1.0,),
    time_zero: str | pd.Timestamp | None = None,
    min_in_event_points: int | None = None,
    progress: bool = False,
    progress_every: int = 1,
) -> pd.DataFrame:
    """Run injection-recovery grids for representative sky positions."""
    _validate_required_columns(
        position_trial_grid,
        [
            POSITION_TRIAL_ID_COLUMN,
            *POSITION_COLUMNS,
            BASE_TRIAL_ID_COLUMN,
            *TRIAL_PARAMETER_COLUMNS,
        ],
        "position_trial_grid",
    )

    if position_trial_grid.empty:
        raise ValueError("position_trial_grid must contain at least one row.")

    progress_every = int(progress_every)
    if progress_every <= 0:
        raise ValueError("progress_every must be positive.")

    rows: list[pd.DataFrame] = []
    grouped = list(position_trial_grid.groupby("sky_position_id", sort=False))
    total = len(grouped)

    for position_index, (sky_position_id, trials) in enumerate(grouped, start=1):
        sky_position_id = str(sky_position_id)

        if sky_position_id not in observation_windows:
            result = make_empty_position_trial_results(
                trials,
                trial_status="error",
                error_message=f"missing observation window for {sky_position_id}",
            )
        else:
            observations = observation_windows[sky_position_id]

            if len(observations) == 0:
                result = make_empty_position_trial_results(
                    trials,
                    trial_status="skipped_no_observations",
                )
            else:
                module9_results = run_injection_recovery_grid(
                    observations=observations,
                    trial_grid=trials.loc[:, TRIAL_PARAMETER_COLUMNS],
                    periods=periods,
                    durations=durations,
                    min_period_days=min_period_days,
                    max_period_days=max_period_days,
                    n_periods=n_periods,
                    period_grid_spacing=period_grid_spacing,
                    min_duration_days=min_duration_days,
                    max_duration_days=max_duration_days,
                    n_durations=n_durations,
                    duration_grid_spacing=duration_grid_spacing,
                    objective=objective,
                    method=method,
                    oversample=oversample,
                    tolerance_fraction=tolerance_fraction,
                    allowed_alias_factors=allowed_alias_factors,
                    time_zero=time_zero,
                    min_in_event_points=min_in_event_points,
                )
                metadata = trials.drop(
                    columns=[
                        column
                        for column in TRIAL_PARAMETER_COLUMNS
                        if column != "trial_id"
                    ]
                )
                result = metadata.merge(
                    module9_results,
                    on="trial_id",
                    how="left",
                    validate="one_to_one",
                )

        rows.append(result)

        if progress and (
            position_index == total or position_index % progress_every == 0
        ):
            print(
                "Completed "
                f"{position_index}/{total} representative-position recovery grids"
            )

    return pd.concat(rows, ignore_index=True)


def summarize_position_recovery_grid(
    position_results: pd.DataFrame,
    groupby_columns: Sequence[str] = (
        "sky_position_id",
        "ra_deg",
        "dec_deg",
        "gaia_g_mag",
        "color_bin",
        "period_days",
        "duration_days",
        "depth_flux",
    ),
) -> pd.DataFrame:
    """Summarize recovery results by position and injected parameters."""
    if position_results.empty:
        raise ValueError("position_results must contain at least one row.")

    groupby_columns = tuple(groupby_columns)
    _validate_required_columns(position_results, groupby_columns, "position_results")

    working = position_results.copy()
    if "trial_status" not in working.columns:
        working["trial_status"] = "ok"
    if "period_recovered_within_tolerance" not in working.columns:
        working["period_recovered_within_tolerance"] = False

    status = working["trial_status"].fillna("").astype(str)
    recovered = working["period_recovered_within_tolerance"].fillna(False).astype(bool)
    working["_successful"] = status == "ok"
    working["_error"] = status == "error"
    working["_skipped"] = status.str.startswith("skipped")
    working["_recovered"] = recovered & working["_successful"]

    for column in (
        "expected_event_snr",
        "n_in_event_points",
        "best_power_sde",
        "best_depth_snr",
    ):
        if column not in working.columns:
            working[column] = np.nan
        working[column] = pd.to_numeric(working[column], errors="coerce")

    trial_count_column = (
        POSITION_TRIAL_ID_COLUMN
        if POSITION_TRIAL_ID_COLUMN in working.columns
        else "trial_id"
    )

    summary = (
        working.groupby(list(groupby_columns), dropna=False)
        .agg(
            n_trials=(trial_count_column, "size"),
            n_successful_trials=("_successful", "sum"),
            n_recovered=("_recovered", "sum"),
            n_error_trials=("_error", "sum"),
            n_skipped_trials=("_skipped", "sum"),
            median_expected_event_snr=("expected_event_snr", "median"),
            median_n_in_event_points=("n_in_event_points", "median"),
            median_best_power_sde=("best_power_sde", "median"),
            median_best_depth_snr=("best_depth_snr", "median"),
        )
        .reset_index()
    )
    count_columns = (
        "n_trials",
        "n_successful_trials",
        "n_recovered",
        "n_error_trials",
        "n_skipped_trials",
    )
    for column in count_columns:
        summary[column] = summary[column].astype(int)

    summary["recovery_fraction"] = summary["n_recovered"] / summary["n_trials"]

    ordered_columns = [
        *groupby_columns,
        "n_trials",
        "n_successful_trials",
        "n_recovered",
        "n_error_trials",
        "n_skipped_trials",
        "recovery_fraction",
        "median_expected_event_snr",
        "median_n_in_event_points",
        "median_best_power_sde",
        "median_best_depth_snr",
    ]

    return (
        summary.loc[:, ordered_columns]
        .sort_values(list(groupby_columns))
        .reset_index(drop=True)
    )


def summarize_position_level_recovery(
    position_results: pd.DataFrame,
    window_summary: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Create a compact one-row-per-position recovery summary."""
    summary = summarize_position_recovery_grid(
        position_results,
        groupby_columns=("sky_position_id", "ra_deg", "dec_deg"),
    ).rename(columns={"recovery_fraction": "overall_recovery_fraction"})

    if "representative_reason" in position_results.columns:
        representative_reason = position_results.loc[
            :, ["sky_position_id", "representative_reason"]
        ].drop_duplicates("sky_position_id")
        summary = summary.merge(
            representative_reason,
            on="sky_position_id",
            how="left",
            validate="one_to_one",
        )

    if window_summary is None:
        return summary

    window_columns = [
        column
        for column in (
            "sky_position_id",
            "n_observations",
            "n_wide_observations",
            "n_red_observations",
            "wide_fraction",
            "red_fraction",
            "max_gap_days",
            "representative_reason",
        )
        if column in window_summary.columns
        and (column == "sky_position_id" or column not in summary.columns)
    ]
    window_info = window_summary.loc[:, window_columns].copy()
    if "n_observations" in window_info.columns:
        window_info = window_info.rename(
            columns={"n_observations": "n_observations_window"}
        )

    return summary.merge(
        window_info,
        on="sky_position_id",
        how="left",
        validate="one_to_one",
    )


def estimate_position_depth_threshold(
    position_recovery_summary: pd.DataFrame,
    threshold_fraction: float = 0.5,
    grouping_columns: Sequence[str] = (
        "sky_position_id",
        "ra_deg",
        "dec_deg",
        "gaia_g_mag",
        "color_bin",
        "period_days",
        "duration_days",
    ),
) -> pd.DataFrame:
    """Estimate sampled depth thresholds by representative sky position."""
    return estimate_recovery_depth_threshold(
        recovery_summary=position_recovery_summary,
        threshold_fraction=threshold_fraction,
        grouping_columns=grouping_columns,
        depth_column="depth_flux",
        recovery_fraction_column="recovery_fraction",
    )


__all__ = [
    "build_position_trial_grid",
    "compute_sky_position_windows",
    "estimate_position_depth_threshold",
    "expand_parameter_grid",
    "get_observation_times",
    "make_empty_position_trial_results",
    "run_position_injection_recovery_grid",
    "summarize_position_level_recovery",
    "summarize_position_recovery_grid",
    "summarize_recovery_grid",
]
