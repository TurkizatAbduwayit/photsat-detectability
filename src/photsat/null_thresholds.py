"""Empirical null-threshold utilities for PhotSat BLS recovery."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from photsat.events import validate_periodic_event_parameters
from photsat.injection_recovery import TRIAL_PARAMETER_COLUMNS, expand_parameter_grid
from photsat.position_recovery import (
    build_position_trial_grid,
    run_position_injection_recovery_grid,
)

DEFAULT_NULL_GROUPBY_COLUMNS = (
    "sky_position_id",
    "ra_deg",
    "dec_deg",
    "gaia_g_mag",
    "color_bin",
)
DEFAULT_NULL_METRIC_COLUMNS = (
    "best_power_sde",
    "best_depth_snr",
    "best_power",
)
DEFAULT_DETECTION_GROUPBY_COLUMNS = (
    "sky_position_id",
    "ra_deg",
    "dec_deg",
    "gaia_g_mag",
    "color_bin",
    "period_days",
    "duration_days",
    "depth_flux",
)


def _as_nonempty_float_array(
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


def _as_nonempty_string_list(values: Sequence[str], name: str) -> list[str]:
    """Return values as a non-empty list of stripped strings."""
    result = [str(value).strip() for value in values]

    if not result or any(value == "" for value in result):
        raise ValueError(f"{name} must contain at least one non-empty string.")

    return result


def _as_seed_list(values: Sequence[int | None]) -> list[int | None]:
    """Return random seeds as a non-empty deterministic list."""
    seeds = list(values)
    if not seeds:
        raise ValueError("random_seeds must contain at least one value.")

    return [None if seed is None else int(seed) for seed in seeds]


def _validate_required_columns(
    frame: pd.DataFrame,
    required_columns: Sequence[str],
    frame_name: str,
) -> None:
    """Validate that a dataframe contains required columns."""
    missing_columns = sorted(set(required_columns) - set(frame.columns))
    if missing_columns:
        raise ValueError(f"Missing required {frame_name} column(s): {missing_columns}")


def _validate_quantile_levels(
    quantile_levels: Sequence[float] | np.ndarray,
) -> list[float]:
    """Validate quantile levels and return them as floats."""
    quantiles = _as_nonempty_float_array(quantile_levels, "quantile_levels")

    if np.any((quantiles < 0.0) | (quantiles > 1.0)):
        raise ValueError("quantile levels must satisfy 0 <= q <= 1.")

    return [float(value) for value in quantiles]


def _quantile_label(quantile: float) -> str:
    """Return a compact label such as q50, q95, or q995."""
    percent = float(quantile) * 100.0
    if np.isclose(percent, round(percent)):
        return f"q{int(round(percent))}"

    text = f"{percent:g}".replace(".", "p")
    return f"q{text}"


def _threshold_column(metric: str, quantile: float) -> str:
    """Return the wide threshold column name for a metric and quantile."""
    return f"{metric}_{_quantile_label(quantile)}"


def make_null_trial_grid(
    magnitude_values: Sequence[float] | np.ndarray,
    color_bins: Sequence[str],
    random_seeds: Sequence[int | None],
    period_days: float = 30.0,
    duration_days: float = 0.25,
    epoch_days: float = 0.0,
) -> pd.DataFrame:
    """Create a Module 9-compatible no-signal trial grid."""
    magnitudes = _as_nonempty_float_array(magnitude_values, "magnitude_values")
    colors = _as_nonempty_string_list(color_bins, "color_bins")
    seeds = _as_seed_list(random_seeds)
    period_days, duration_days = validate_periodic_event_parameters(
        period_days=period_days,
        duration_days=duration_days,
    )
    epoch_days = float(epoch_days)

    if not np.isfinite(epoch_days):
        raise ValueError("epoch_days must be finite.")

    return expand_parameter_grid(
        magnitude_values=magnitudes,
        color_bins=colors,
        period_days_values=[period_days],
        duration_days_values=[duration_days],
        depth_flux_values=[0.0],
        random_seeds=seeds,
        epoch_days_values=[epoch_days],
    )


def run_position_null_bls_grid(
    observation_windows: Mapping[str, pd.DataFrame],
    representative_positions: pd.DataFrame,
    null_trial_grid: pd.DataFrame,
    periods: Sequence[float] | np.ndarray | None = None,
    durations: Sequence[float] | np.ndarray | None = None,
    min_period_days: float = 1.0,
    max_period_days: float = 90.0,
    n_periods: int = 700,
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
    progress: bool = False,
    progress_every: int = 1,
) -> pd.DataFrame:
    """Run depth-zero BLS trials for representative positions."""
    _validate_required_columns(
        null_trial_grid, TRIAL_PARAMETER_COLUMNS, "null_trial_grid"
    )
    if not np.allclose(
        pd.to_numeric(null_trial_grid["depth_flux"], errors="coerce"),
        0.0,
        equal_nan=False,
    ):
        raise ValueError("null_trial_grid must have depth_flux equal to 0.0.")

    position_trial_grid = build_position_trial_grid(
        representative_positions=representative_positions,
        trial_grid=null_trial_grid,
    )
    results = run_position_injection_recovery_grid(
        observation_windows=observation_windows,
        position_trial_grid=position_trial_grid,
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
        progress=progress,
        progress_every=progress_every,
    )
    results["is_null_trial"] = True

    return results


def summarize_null_bls_thresholds(
    null_results: pd.DataFrame,
    groupby_columns: Sequence[str] = DEFAULT_NULL_GROUPBY_COLUMNS,
    metric_columns: Sequence[str] = DEFAULT_NULL_METRIC_COLUMNS,
    quantile_levels: Sequence[float] | np.ndarray = (0.5, 0.9, 0.95, 0.99),
) -> pd.DataFrame:
    """Compute empirical BLS metric thresholds from successful null trials."""
    if null_results.empty:
        raise ValueError("null_results must contain at least one row.")

    groupby_columns = tuple(groupby_columns)
    metric_columns = tuple(metric_columns)
    quantiles = _validate_quantile_levels(quantile_levels)
    _validate_required_columns(null_results, groupby_columns, "null_results")
    _validate_required_columns(null_results, metric_columns, "null_results")

    working = null_results.copy()
    if "trial_status" not in working.columns:
        working["trial_status"] = "ok"

    status = working["trial_status"].fillna("").astype(str)
    working["_successful"] = status == "ok"
    working["_error"] = status == "error"
    working["_skipped"] = status.str.startswith("skipped")

    for metric in metric_columns:
        working[metric] = pd.to_numeric(working[metric], errors="coerce")

    count_summary = (
        working.groupby(list(groupby_columns), dropna=False)
        .agg(
            n_null_trials=("trial_status", "size"),
            n_successful_null_trials=("_successful", "sum"),
            n_error_null_trials=("_error", "sum"),
            n_skipped_null_trials=("_skipped", "sum"),
        )
        .reset_index()
    )

    successful = working.loc[working["_successful"]].copy()
    if successful.empty:
        return count_summary.iloc[0:0].copy()

    rows: list[dict[str, Any]] = []
    for group_values, group in successful.groupby(list(groupby_columns), dropna=False):
        if not isinstance(group_values, tuple):
            group_values = (group_values,)

        row = dict(zip(groupby_columns, group_values, strict=True))
        for metric in metric_columns:
            values = group[metric].dropna()
            for quantile in quantiles:
                column = _threshold_column(metric, quantile)
                row[column] = (
                    float(values.quantile(quantile)) if not values.empty else np.nan
                )
        rows.append(row)

    threshold_summary = pd.DataFrame(rows)
    output = count_summary.merge(
        threshold_summary,
        on=list(groupby_columns),
        how="inner",
        validate="one_to_one",
    )

    for column in (
        "n_null_trials",
        "n_successful_null_trials",
        "n_error_null_trials",
        "n_skipped_null_trials",
    ):
        output[column] = output[column].astype(int)

    return output.sort_values(list(groupby_columns)).reset_index(drop=True)


def apply_null_thresholds(
    recovery_results: pd.DataFrame,
    null_thresholds: pd.DataFrame,
    groupby_columns: Sequence[str] = DEFAULT_NULL_GROUPBY_COLUMNS,
    sde_quantile: float = 0.99,
    depth_snr_quantile: float = 0.99,
    require_period_recovery: bool = True,
    require_status_ok: bool = True,
) -> pd.DataFrame:
    """Apply empirical null thresholds to injection-recovery trial results."""
    groupby_columns = tuple(groupby_columns)
    _validate_required_columns(recovery_results, groupby_columns, "recovery_results")
    _validate_required_columns(null_thresholds, groupby_columns, "null_thresholds")

    sde_column = _threshold_column("best_power_sde", sde_quantile)
    depth_snr_column = _threshold_column("best_depth_snr", depth_snr_quantile)
    _validate_required_columns(
        null_thresholds,
        [sde_column, depth_snr_column],
        "null_thresholds",
    )

    thresholds = null_thresholds.loc[
        :,
        [*groupby_columns, sde_column, depth_snr_column],
    ].rename(
        columns={
            sde_column: "null_best_power_sde_threshold",
            depth_snr_column: "null_best_depth_snr_threshold",
        }
    )
    output = recovery_results.copy().merge(
        thresholds,
        on=list(groupby_columns),
        how="left",
        validate="many_to_one",
    )
    output["null_sde_quantile"] = float(sde_quantile)
    output["null_depth_snr_quantile"] = float(depth_snr_quantile)

    for column in ("best_power_sde", "best_depth_snr"):
        if column not in output.columns:
            output[column] = np.nan
        output[column] = pd.to_numeric(output[column], errors="coerce")

    output["passes_null_sde_threshold"] = (
        output["best_power_sde"] >= output["null_best_power_sde_threshold"]
    ).fillna(False)
    output["passes_null_depth_snr_threshold"] = (
        output["best_depth_snr"] >= output["null_best_depth_snr_threshold"]
    ).fillna(False)
    output["passes_null_thresholds"] = (
        output["passes_null_sde_threshold"] & output["passes_null_depth_snr_threshold"]
    )

    detected = output["passes_null_thresholds"].astype(bool)
    if require_period_recovery:
        recovered = (
            output["period_recovered_within_tolerance"].fillna(False).astype(bool)
            if "period_recovered_within_tolerance" in output.columns
            else pd.Series(False, index=output.index)
        )
        detected = detected & recovered

    if require_status_ok:
        status_ok = (
            output["trial_status"].fillna("").astype(str) == "ok"
            if "trial_status" in output.columns
            else pd.Series(False, index=output.index)
        )
        detected = detected & status_ok

    output["detected_with_null_threshold"] = detected.fillna(False).astype(bool)

    return output


def summarize_detection_with_null_thresholds(
    thresholded_results: pd.DataFrame,
    groupby_columns: Sequence[str] = DEFAULT_DETECTION_GROUPBY_COLUMNS,
) -> pd.DataFrame:
    """Summarize detection fractions after applying null thresholds."""
    if thresholded_results.empty:
        raise ValueError("thresholded_results must contain at least one row.")

    groupby_columns = tuple(groupby_columns)
    _validate_required_columns(
        thresholded_results, groupby_columns, "thresholded_results"
    )

    working = thresholded_results.copy()
    if "trial_status" not in working.columns:
        working["trial_status"] = "ok"

    status = working["trial_status"].fillna("").astype(str)
    working["_successful"] = status == "ok"

    recovered = (
        working["period_recovered_within_tolerance"].fillna(False).astype(bool)
        if "period_recovered_within_tolerance" in working.columns
        else pd.Series(False, index=working.index)
    )
    passes = (
        working["passes_null_thresholds"].fillna(False).astype(bool)
        if "passes_null_thresholds" in working.columns
        else pd.Series(False, index=working.index)
    )
    detected = (
        working["detected_with_null_threshold"].fillna(False).astype(bool)
        if "detected_with_null_threshold" in working.columns
        else pd.Series(False, index=working.index)
    )
    working["_period_recovered"] = recovered & working["_successful"]
    working["_passes_null"] = passes & working["_successful"]
    working["_detected_null"] = detected

    for column in (
        "expected_event_snr",
        "best_power_sde",
        "best_depth_snr",
    ):
        if column not in working.columns:
            working[column] = np.nan
        working[column] = pd.to_numeric(working[column], errors="coerce")

    trial_count_column = (
        "position_trial_id" if "position_trial_id" in working.columns else "trial_id"
    )
    summary = (
        working.groupby(list(groupby_columns), dropna=False)
        .agg(
            n_trials=(trial_count_column, "size"),
            n_successful_trials=("_successful", "sum"),
            n_period_recovered=("_period_recovered", "sum"),
            n_passing_null_thresholds=("_passes_null", "sum"),
            n_detected_with_null_threshold=("_detected_null", "sum"),
            median_expected_event_snr=("expected_event_snr", "median"),
            median_best_power_sde=("best_power_sde", "median"),
            median_best_depth_snr=("best_depth_snr", "median"),
        )
        .reset_index()
    )

    count_columns = (
        "n_trials",
        "n_successful_trials",
        "n_period_recovered",
        "n_passing_null_thresholds",
        "n_detected_with_null_threshold",
    )
    for column in count_columns:
        summary[column] = summary[column].astype(int)

    summary["period_recovery_fraction"] = (
        summary["n_period_recovered"] / summary["n_trials"]
    )
    summary["null_threshold_pass_fraction"] = (
        summary["n_passing_null_thresholds"] / summary["n_trials"]
    )
    summary["detection_fraction_with_null_threshold"] = (
        summary["n_detected_with_null_threshold"] / summary["n_trials"]
    )

    ordered_columns = [
        *groupby_columns,
        "n_trials",
        "n_successful_trials",
        "n_period_recovered",
        "n_passing_null_thresholds",
        "n_detected_with_null_threshold",
        "period_recovery_fraction",
        "null_threshold_pass_fraction",
        "detection_fraction_with_null_threshold",
        "median_expected_event_snr",
        "median_best_power_sde",
        "median_best_depth_snr",
    ]

    return (
        summary.loc[:, ordered_columns]
        .sort_values(list(groupby_columns))
        .reset_index(drop=True)
    )


def summarize_position_level_detection_with_null_thresholds(
    thresholded_results: pd.DataFrame,
    window_summary: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Create one-row-per-position detection summaries with null thresholds."""
    summary = summarize_detection_with_null_thresholds(
        thresholded_results,
        groupby_columns=("sky_position_id", "ra_deg", "dec_deg"),
    ).rename(
        columns={
            "period_recovery_fraction": "overall_period_recovery_fraction",
            "null_threshold_pass_fraction": "overall_null_threshold_pass_fraction",
            "detection_fraction_with_null_threshold": (
                "overall_detection_fraction_with_null_threshold"
            ),
        }
    )

    if "representative_reason" in thresholded_results.columns:
        reasons = thresholded_results.loc[
            :, ["sky_position_id", "representative_reason"]
        ].drop_duplicates("sky_position_id")
        summary = summary.merge(
            reasons,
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


def estimate_depth_threshold_with_null_detection(
    detection_summary: pd.DataFrame,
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
    depth_column: str = "depth_flux",
    detection_fraction_column: str = "detection_fraction_with_null_threshold",
) -> pd.DataFrame:
    """Estimate sampled depth thresholds using null-threshold detection fraction."""
    threshold_fraction = float(threshold_fraction)
    if not np.isfinite(threshold_fraction) or not 0.0 <= threshold_fraction <= 1.0:
        raise ValueError(
            "threshold_fraction must satisfy 0 <= threshold_fraction <= 1."
        )

    if detection_summary.empty:
        raise ValueError("detection_summary must contain at least one row.")

    grouping_columns = tuple(grouping_columns)
    required_columns = set(grouping_columns) | {
        depth_column,
        detection_fraction_column,
    }
    _validate_required_columns(detection_summary, required_columns, "detection_summary")

    working = detection_summary.copy()
    working[depth_column] = pd.to_numeric(working[depth_column], errors="coerce")
    working[detection_fraction_column] = pd.to_numeric(
        working[detection_fraction_column],
        errors="coerce",
    )

    rows: list[dict[str, Any]] = []
    for group_values, group in working.groupby(list(grouping_columns), dropna=False):
        if not isinstance(group_values, tuple):
            group_values = (group_values,)

        row = dict(zip(grouping_columns, group_values, strict=True))
        group = group.sort_values(depth_column)
        reached = group[group[detection_fraction_column] >= threshold_fraction]

        row["threshold_fraction"] = threshold_fraction
        if reached.empty:
            row["depth_flux_threshold"] = np.nan
            row["detection_fraction_at_threshold"] = np.nan
            row["threshold_status"] = "not_reached"
        else:
            first = reached.iloc[0]
            row["depth_flux_threshold"] = float(first[depth_column])
            row["detection_fraction_at_threshold"] = float(
                first[detection_fraction_column]
            )
            row["threshold_status"] = "reached"

        rows.append(row)

    return pd.DataFrame(rows).sort_values(list(grouping_columns)).reset_index(drop=True)


__all__ = [
    "apply_null_thresholds",
    "estimate_depth_threshold_with_null_detection",
    "make_null_trial_grid",
    "run_position_null_bls_grid",
    "summarize_detection_with_null_thresholds",
    "summarize_null_bls_thresholds",
    "summarize_position_level_detection_with_null_thresholds",
]
