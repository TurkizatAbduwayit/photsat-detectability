"""Controlled injection-recovery grid utilities for PhotSat light curves.

This module extends the single-target Module 8 BLS recovery workflow to a
controlled grid of synthetic injections. It intentionally reuses the existing
Module 7 light-curve simulation and Module 8 BLS recovery functions rather than
reimplementing FoV geometry, noise models, or period-search logic.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from photsat.events import validate_periodic_event_parameters
from photsat.lightcurve import (
    simulate_photsat_light_curve,
    summarize_synthetic_light_curve,
)
from photsat.recovery import (
    make_bls_duration_grid,
    make_bls_period_grid,
    run_bls_periodogram,
    summarize_bls_recovery,
)

DEFAULT_GROUPBY_COLUMNS = (
    "gaia_g_mag",
    "color_bin",
    "period_days",
    "duration_days",
    "depth_flux",
)

TRIAL_PARAMETER_COLUMNS = (
    "trial_id",
    "gaia_g_mag",
    "color_bin",
    "period_days",
    "duration_days",
    "depth_flux",
    "epoch_days",
    "random_seed",
)

LIGHT_CURVE_SUMMARY_COLUMNS = (
    "n_observations",
    "n_in_event_points",
    "n_out_event_points",
    "n_wide_in_event_points",
    "n_red_in_event_points",
    "median_sigma_flux_fraction",
    "effective_sigma_flux_fraction",
    "expected_event_snr",
)

BLS_RESULT_COLUMNS = (
    "best_period_days",
    "best_duration_days",
    "best_transit_time_days",
    "best_depth_flux",
    "best_power",
    "best_power_sde",
    "best_depth_snr",
    "period_fractional_error",
    "period_recovered_within_tolerance",
)


def _as_nonempty_float_array(
    values: Sequence[float] | np.ndarray, name: str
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


def _as_nonempty_str_list(values: Sequence[str], name: str) -> list[str]:
    """Return values as a non-empty list of stripped strings."""
    result = [str(value).strip() for value in values]

    if not result or any(value == "" for value in result):
        raise ValueError(f"{name} must contain at least one non-empty string.")

    return result


def _as_seed_list(values: Sequence[int | None] | None) -> list[int | None]:
    """Return random seeds as a list of integers or None."""
    if values is None:
        return [None]

    seeds = list(values)
    if not seeds:
        raise ValueError("random_seeds must contain at least one value.")

    normalized: list[int | None] = []
    for seed in seeds:
        if seed is None:
            normalized.append(None)
        else:
            normalized.append(int(seed))

    return normalized


def _validate_depth_values(
    depth_flux_values: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Validate fractional flux depths."""
    depths = _as_nonempty_float_array(depth_flux_values, "depth_flux_values")

    if np.any((depths < 0.0) | (depths > 1.0)):
        raise ValueError("depth_flux values must satisfy 0 <= depth_flux <= 1.")

    return depths


def _trial_to_dict(trial: Mapping[str, Any] | pd.Series) -> dict[str, Any]:
    """Convert a trial row or mapping to a plain dictionary."""
    if isinstance(trial, pd.Series):
        return trial.to_dict()

    return dict(trial)


def _validate_trial_parameters(trial: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalize one injection-recovery trial parameter set."""
    missing = [column for column in TRIAL_PARAMETER_COLUMNS if column not in trial]
    if missing:
        raise ValueError(f"Missing required trial parameter(s): {missing}")

    period_days, duration_days = validate_periodic_event_parameters(
        period_days=float(trial["period_days"]),
        duration_days=float(trial["duration_days"]),
    )
    depth_flux = float(trial["depth_flux"])
    epoch_days = float(trial["epoch_days"])
    gaia_g_mag = float(trial["gaia_g_mag"])

    if not np.isfinite(gaia_g_mag):
        raise ValueError("gaia_g_mag must be finite.")

    if not np.isfinite(epoch_days):
        raise ValueError("epoch_days must be finite.")

    if not np.isfinite(depth_flux) or depth_flux < 0.0 or depth_flux > 1.0:
        raise ValueError("depth_flux must satisfy 0 <= depth_flux <= 1.")

    random_seed = trial["random_seed"]
    if pd.isna(random_seed):
        random_seed = None
    elif random_seed is not None:
        random_seed = int(random_seed)

    return {
        "trial_id": int(trial["trial_id"]),
        "gaia_g_mag": gaia_g_mag,
        "color_bin": str(trial["color_bin"]).strip(),
        "period_days": period_days,
        "duration_days": duration_days,
        "depth_flux": depth_flux,
        "epoch_days": epoch_days,
        "random_seed": random_seed,
    }


def _empty_bls_result() -> dict[str, Any]:
    """Return NaN/False placeholders for a trial with no BLS result."""
    return {
        "best_period_days": np.nan,
        "best_duration_days": np.nan,
        "best_transit_time_days": np.nan,
        "best_depth_flux": np.nan,
        "best_power": np.nan,
        "best_power_sde": np.nan,
        "best_depth_snr": np.nan,
        "period_fractional_error": np.nan,
        "period_recovered_within_tolerance": False,
    }


def _make_periods_if_needed(
    periods: Sequence[float] | np.ndarray | None,
    min_period_days: float,
    max_period_days: float,
    n_periods: int,
    period_grid_spacing: str,
) -> np.ndarray:
    """Return an explicit BLS period grid."""
    if periods is not None:
        return _as_nonempty_float_array(periods, "periods")

    return make_bls_period_grid(
        min_period_days=min_period_days,
        max_period_days=max_period_days,
        n_periods=n_periods,
        spacing=period_grid_spacing,
    )


def _make_durations_if_needed(
    durations: Sequence[float] | np.ndarray | None,
    min_duration_days: float,
    max_duration_days: float,
    n_durations: int,
    duration_grid_spacing: str,
) -> np.ndarray:
    """Return an explicit BLS duration grid."""
    if durations is not None:
        return _as_nonempty_float_array(durations, "durations")

    return make_bls_duration_grid(
        min_duration_days=min_duration_days,
        max_duration_days=max_duration_days,
        n_durations=n_durations,
        spacing=duration_grid_spacing,
    )


def expand_parameter_grid(
    magnitude_values: Sequence[float] | np.ndarray,
    color_bins: Sequence[str],
    period_days_values: Sequence[float] | np.ndarray,
    duration_days_values: Sequence[float] | np.ndarray,
    depth_flux_values: Sequence[float] | np.ndarray,
    random_seeds: Sequence[int | None] | None,
    epoch_days_values: Sequence[float] | np.ndarray | None = None,
    n_epoch_samples: int | None = None,
) -> pd.DataFrame:
    """Expand injection parameters into a trial table.

    Epochs can be provided directly through ``epoch_days_values`` or generated
    per period with ``n_epoch_samples``. Generated epochs are evenly spaced in
    the interval ``[0, period_days)``.
    """
    magnitudes = _as_nonempty_float_array(magnitude_values, "magnitude_values")
    colors = _as_nonempty_str_list(color_bins, "color_bins")
    periods = _as_nonempty_float_array(period_days_values, "period_days_values")
    durations = _as_nonempty_float_array(duration_days_values, "duration_days_values")
    depths = _validate_depth_values(depth_flux_values)
    seeds = _as_seed_list(random_seeds)

    if np.any(periods <= 0.0):
        raise ValueError("period_days values must be positive.")

    if np.any(durations <= 0.0):
        raise ValueError("duration_days values must be positive.")

    if epoch_days_values is not None and n_epoch_samples is not None:
        raise ValueError("Pass either epoch_days_values or n_epoch_samples, not both.")

    if epoch_days_values is None and n_epoch_samples is None:
        epoch_days_values = [0.0]

    if epoch_days_values is not None:
        fixed_epochs = _as_nonempty_float_array(epoch_days_values, "epoch_days_values")
    else:
        fixed_epochs = None
        n_epoch_samples = int(n_epoch_samples)  # type: ignore[arg-type]
        if n_epoch_samples <= 0:
            raise ValueError("n_epoch_samples must be positive.")

    rows: list[dict[str, Any]] = []
    trial_id = 0

    for magnitude in magnitudes:
        for color_bin in colors:
            for period_days in periods:
                if fixed_epochs is None:
                    epochs = np.linspace(
                        0.0, period_days, n_epoch_samples, endpoint=False
                    )
                else:
                    epochs = fixed_epochs

                for duration_days in durations:
                    validate_periodic_event_parameters(
                        period_days=float(period_days),
                        duration_days=float(duration_days),
                    )
                    for depth_flux in depths:
                        for epoch_days in epochs:
                            for random_seed in seeds:
                                rows.append(
                                    {
                                        "trial_id": trial_id,
                                        "gaia_g_mag": float(magnitude),
                                        "color_bin": color_bin,
                                        "period_days": float(period_days),
                                        "duration_days": float(duration_days),
                                        "depth_flux": float(depth_flux),
                                        "epoch_days": float(epoch_days),
                                        "random_seed": random_seed,
                                    }
                                )
                                trial_id += 1

    return pd.DataFrame(rows, columns=TRIAL_PARAMETER_COLUMNS)


def run_single_injection_recovery_trial(
    observations: pd.DataFrame,
    trial: Mapping[str, Any] | pd.Series,
    periods: Sequence[float] | np.ndarray | None = None,
    durations: Sequence[float] | np.ndarray | None = None,
    min_period_days: float = 1.0,
    max_period_days: float = 120.0,
    n_periods: int = 5000,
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
) -> dict[str, Any]:
    """Run one synthetic injection and BLS recovery trial."""
    trial_parameters = _validate_trial_parameters(_trial_to_dict(trial))
    search_periods = _make_periods_if_needed(
        periods=periods,
        min_period_days=min_period_days,
        max_period_days=max_period_days,
        n_periods=n_periods,
        period_grid_spacing=period_grid_spacing,
    )
    search_durations = _make_durations_if_needed(
        durations=durations,
        min_duration_days=min_duration_days,
        max_duration_days=max_duration_days,
        n_durations=n_durations,
        duration_grid_spacing=duration_grid_spacing,
    )

    light_curve = simulate_photsat_light_curve(
        observations=observations,
        period_days=trial_parameters["period_days"],
        epoch_days=trial_parameters["epoch_days"],
        duration_days=trial_parameters["duration_days"],
        depth_flux=trial_parameters["depth_flux"],
        magnitude=trial_parameters["gaia_g_mag"],
        color_bin=trial_parameters["color_bin"],
        random_seed=trial_parameters["random_seed"],
        time_zero=time_zero,
    )
    light_curve_summary = summarize_synthetic_light_curve(light_curve)

    result: dict[str, Any] = {
        **trial_parameters,
        **{
            column: light_curve_summary.get(column, np.nan)
            for column in LIGHT_CURVE_SUMMARY_COLUMNS
        },
    }

    if min_in_event_points is not None:
        min_in_event_points = int(min_in_event_points)
        if min_in_event_points < 0:
            raise ValueError("min_in_event_points must be non-negative.")

        if result["n_in_event_points"] < min_in_event_points:
            result.update(_empty_bls_result())
            result["trial_status"] = "skipped_insufficient_in_event_points"
            result["error_message"] = ""
            return result

    periodogram = run_bls_periodogram(
        light_curve=light_curve,
        periods=search_periods,
        durations=search_durations,
        objective=objective,  # type: ignore[arg-type]
        method=method,  # type: ignore[arg-type]
        oversample=oversample,
    )
    bls_summary = summarize_bls_recovery(
        periodogram=periodogram,
        injected_period_days=trial_parameters["period_days"],
        injected_duration_days=trial_parameters["duration_days"],
        injected_depth_flux=trial_parameters["depth_flux"],
        tolerance_fraction=tolerance_fraction,
        allowed_alias_factors=allowed_alias_factors,
    )

    result.update(
        {column: bls_summary.get(column, np.nan) for column in BLS_RESULT_COLUMNS}
    )
    result["trial_status"] = "ok"
    result["error_message"] = ""

    return result


def run_injection_recovery_grid(
    observations: pd.DataFrame,
    trial_grid: pd.DataFrame,
    periods: Sequence[float] | np.ndarray | None = None,
    durations: Sequence[float] | np.ndarray | None = None,
    min_period_days: float = 1.0,
    max_period_days: float = 120.0,
    n_periods: int = 5000,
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
    progress_every: int = 25,
) -> pd.DataFrame:
    """Run a complete injection-recovery grid, one row per trial.

    Trial-level failures are recorded in ``trial_status`` and ``error_message``
    so that a single failed injection does not abort the entire grid.
    """
    if trial_grid.empty:
        raise ValueError("trial_grid must contain at least one row.")

    search_periods = _make_periods_if_needed(
        periods=periods,
        min_period_days=min_period_days,
        max_period_days=max_period_days,
        n_periods=n_periods,
        period_grid_spacing=period_grid_spacing,
    )
    search_durations = _make_durations_if_needed(
        durations=durations,
        min_duration_days=min_duration_days,
        max_duration_days=max_duration_days,
        n_durations=n_durations,
        duration_grid_spacing=duration_grid_spacing,
    )

    rows: list[dict[str, Any]] = []
    total = len(trial_grid)

    for position, (_, trial) in enumerate(trial_grid.iterrows(), start=1):
        try:
            result = run_single_injection_recovery_trial(
                observations=observations,
                trial=trial,
                periods=search_periods,
                durations=search_durations,
                objective=objective,
                method=method,
                oversample=oversample,
                tolerance_fraction=tolerance_fraction,
                allowed_alias_factors=allowed_alias_factors,
                time_zero=time_zero,
                min_in_event_points=min_in_event_points,
            )
        except Exception as exc:  # noqa: BLE001 - deliberate trial-level isolation.
            result = _trial_to_dict(trial)
            result.update(_empty_bls_result())
            result["trial_status"] = "error"
            result["error_message"] = str(exc)

        rows.append(result)

        if progress and (position == total or position % int(progress_every) == 0):
            print(f"Completed {position}/{total} injection-recovery trials")

    return pd.DataFrame(rows)


def summarize_recovery_grid(
    trial_results: pd.DataFrame,
    groupby_columns: Sequence[str] = DEFAULT_GROUPBY_COLUMNS,
) -> pd.DataFrame:
    """Summarize recovery fraction and diagnostics by grid coordinates."""
    if trial_results.empty:
        raise ValueError("trial_results must contain at least one row.")

    groupby_columns = tuple(groupby_columns)
    missing_group_columns = sorted(set(groupby_columns) - set(trial_results.columns))
    if missing_group_columns:
        raise ValueError(f"Missing groupby column(s): {missing_group_columns}")

    status = (
        trial_results["trial_status"].astype(str)
        if "trial_status" in trial_results.columns
        else pd.Series("ok", index=trial_results.index)
    )
    recovered = (
        trial_results["period_recovered_within_tolerance"].fillna(False).astype(bool)
        if "period_recovered_within_tolerance" in trial_results.columns
        else pd.Series(False, index=trial_results.index)
    )

    working = trial_results.copy()
    working["_successful"] = status == "ok"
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

    summary = (
        working.groupby(list(groupby_columns), dropna=False)
        .agg(
            n_trials=("trial_id", "size"),
            n_successful_trials=("_successful", "sum"),
            n_recovered=("_recovered", "sum"),
            median_expected_event_snr=("expected_event_snr", "median"),
            median_n_in_event_points=("n_in_event_points", "median"),
            median_best_power_sde=("best_power_sde", "median"),
            median_best_depth_snr=("best_depth_snr", "median"),
        )
        .reset_index()
    )
    summary["n_successful_trials"] = summary["n_successful_trials"].astype(int)
    summary["n_recovered"] = summary["n_recovered"].astype(int)
    summary["recovery_fraction"] = summary["n_recovered"] / summary["n_trials"]

    ordered_columns = [
        *groupby_columns,
        "n_trials",
        "n_successful_trials",
        "n_recovered",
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


def estimate_recovery_depth_threshold(
    recovery_summary: pd.DataFrame,
    threshold_fraction: float = 0.5,
    grouping_columns: Sequence[str] = (
        "gaia_g_mag",
        "color_bin",
        "period_days",
        "duration_days",
    ),
    depth_column: str = "depth_flux",
    recovery_fraction_column: str = "recovery_fraction",
) -> pd.DataFrame:
    """Estimate the minimum depth reaching a target recovery fraction."""
    threshold_fraction = float(threshold_fraction)
    if not np.isfinite(threshold_fraction) or not 0.0 <= threshold_fraction <= 1.0:
        raise ValueError(
            "threshold_fraction must satisfy 0 <= threshold_fraction <= 1."
        )

    if recovery_summary.empty:
        raise ValueError("recovery_summary must contain at least one row.")

    grouping_columns = tuple(grouping_columns)
    required_columns = set(grouping_columns) | {depth_column, recovery_fraction_column}
    missing_columns = sorted(required_columns - set(recovery_summary.columns))
    if missing_columns:
        raise ValueError(f"Missing required column(s): {missing_columns}")

    working = recovery_summary.copy()
    working[depth_column] = pd.to_numeric(working[depth_column], errors="coerce")
    working[recovery_fraction_column] = pd.to_numeric(
        working[recovery_fraction_column],
        errors="coerce",
    )

    rows: list[dict[str, Any]] = []
    for group_values, group in working.groupby(list(grouping_columns), dropna=False):
        if not isinstance(group_values, tuple):
            group_values = (group_values,)

        row = dict(zip(grouping_columns, group_values, strict=True))
        group = group.sort_values(depth_column)
        reached = group[group[recovery_fraction_column] >= threshold_fraction]

        row["threshold_fraction"] = threshold_fraction
        if reached.empty:
            row["depth_flux_threshold"] = np.nan
            row["recovery_fraction_at_threshold"] = np.nan
            row["threshold_status"] = "not_reached"
        else:
            first = reached.iloc[0]
            row["depth_flux_threshold"] = float(first[depth_column])
            row["recovery_fraction_at_threshold"] = float(
                first[recovery_fraction_column]
            )
            row["threshold_status"] = "reached"

        rows.append(row)

    return pd.DataFrame(rows).sort_values(list(grouping_columns)).reset_index(drop=True)
