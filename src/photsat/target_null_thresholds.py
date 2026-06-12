"""Target-specific null BLS threshold diagnostics for Module 17.

These helpers run no-signal BLS trials for the same selected targets used in
Module 16 and apply empirical q95/q99 thresholds back to Module 16 recovery
rows. The outputs are false-alarm-aware diagnostics, not final detections or
final FAP calibration.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from photsat.target_recovery import (
    run_single_target_recovery_trial,
    validate_priority_recovery_targets,
)

FORBIDDEN_DETECTION_COLUMNS = {
    "detected",
    "detection_probability",
    "final_detectability",
}

NULL_GROUP_COLUMNS = (
    "target_index",
    "target_id",
    "target_name",
    "ra_deg",
    "dec_deg",
    "gaia_g_mag",
    "color_bin",
)


def _quantile_label(quantile: float) -> str:
    percent = float(quantile) * 100.0
    if np.isclose(percent, round(percent)):
        return f"q{int(round(percent))}"
    return f"q{percent:g}".replace(".", "p")


def safe_quantile(values: Sequence[float] | np.ndarray, q: float) -> float:
    """Return a finite-value quantile, or NaN for no finite values."""
    array = np.asarray(values, dtype=float)
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return np.nan
    return float(np.quantile(finite, float(q)))


def _bool_sum(values: pd.Series) -> int:
    return int(values.fillna(False).astype(bool).sum())


def _has_no_forbidden_detection_columns(frame: pd.DataFrame) -> bool:
    return len(FORBIDDEN_DETECTION_COLUMNS & set(frame.columns)) == 0


def validate_null_threshold_targets(targets: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize selected targets for Module 17 null trials."""
    output = validate_priority_recovery_targets(targets).copy()
    output["module17_target_id"] = [
        f"module17_target_{index:03d}" for index in range(len(output))
    ]
    output["module17_target_quality_flags"] = output.get(
        "module16_input_flags",
        pd.Series("ok", index=output.index),
    ).fillna("ok")
    return output


def build_target_null_trial_grid(
    targets: pd.DataFrame,
    null_random_seeds: Sequence[int],
) -> pd.DataFrame:
    """Return one depth-zero null BLS trial per target and random seed."""
    targets = validate_null_threshold_targets(targets)
    seeds = [int(seed) for seed in null_random_seeds]
    if not seeds:
        raise ValueError("null_random_seeds must contain at least one seed.")

    rows: list[dict[str, Any]] = []
    null_trial_id = 0
    for _, target in targets.iterrows():
        for seed in seeds:
            rows.append(
                {
                    "module17_null_trial_id": f"module17_null_trial_{null_trial_id:06d}",
                    "null_trial_id": null_trial_id,
                    "trial_id": null_trial_id,
                    "target_index": int(target["target_index"]),
                    "target_id": target["target_id"],
                    "target_name": target["target_name"],
                    "module17_target_id": target["module17_target_id"],
                    "ra_deg": float(target["ra_deg"]),
                    "dec_deg": float(target["dec_deg"]),
                    "sky_position_key": target["sky_position_key"],
                    "gaia_g_mag": float(target["gaia_g_mag"]),
                    "color_bin": str(target["color_bin"]),
                    "period_days": float(target["period_days"]),
                    "duration_days": float(target["duration_days"]),
                    "depth_flux_original": float(target["depth_flux"]),
                    "depth_flux": 0.0,
                    "epoch_days": float(target["epoch_days"]),
                    "random_seed": seed,
                    "snr_screening_rank": target.get("snr_screening_rank", np.nan),
                    "snr_screening_score": target.get("snr_screening_score", np.nan),
                    "epoch_expected_event_snr": target.get(
                        "epoch_expected_event_snr", np.nan
                    ),
                    "phase_snr_median": target.get("phase_snr_median", np.nan),
                    "n_observations": target.get("n_observations", np.nan),
                    "valid_module17_inputs": bool(
                        target.get("valid_module16_inputs", False)
                    ),
                    "module17_target_quality_flags": target.get(
                        "module17_target_quality_flags", "ok"
                    ),
                }
            )
            null_trial_id += 1

    grid = pd.DataFrame(rows)
    if not np.allclose(grid["depth_flux"], 0.0):
        raise ValueError("All null trial depth_flux values must be 0.0.")
    return grid


def run_single_target_null_bls_trial(
    window: pd.DataFrame | None,
    trial: pd.Series | Mapping[str, Any],
    periods: np.ndarray,
    durations: np.ndarray,
    objective: str,
    method: str,
    oversample: int,
    time_zero: pd.Timestamp,
) -> dict[str, Any]:
    """Run one depth-zero no-signal target BLS trial."""
    trial_row = trial.to_dict() if isinstance(trial, pd.Series) else dict(trial)
    trial_row["depth_flux"] = 0.0
    result = run_single_target_recovery_trial(
        window=window,
        trial=trial_row,
        periods=periods,
        durations=durations,
        objective=objective,
        method=method,
        oversample=oversample,
        tolerance_fraction=0.02,
        allowed_alias_factors=(1.0,),
        time_zero=time_zero,
        min_in_event_points=None,
    )
    result["depth_flux_original"] = trial_row.get("depth_flux_original", np.nan)
    result["depth_flux"] = 0.0
    result["is_null_trial"] = True
    result["null_diagnostic_only"] = True
    result["expected_event_snr"] = 0.0
    if "null_trial_id" in trial_row:
        result["null_trial_id"] = int(trial_row["null_trial_id"])
    if "module17_null_trial_id" in trial_row:
        result["module17_null_trial_id"] = trial_row["module17_null_trial_id"]
    return result


def run_target_null_bls_grid(
    null_trial_grid: pd.DataFrame,
    windows_by_position: Mapping[str, pd.DataFrame],
    periods: np.ndarray,
    durations: np.ndarray,
    objective: str = "snr",
    method: str = "fast",
    oversample: int = 10,
    time_zero: pd.Timestamp = pd.Timestamp("2028-01-01"),
    progress: bool = False,
    progress_every: int = 25,
) -> pd.DataFrame:
    """Run target-specific no-signal BLS trials with row-level isolation."""
    if null_trial_grid.empty:
        raise ValueError("null_trial_grid must contain at least one row.")
    if not np.allclose(pd.to_numeric(null_trial_grid["depth_flux"], errors="coerce"), 0.0):
        raise ValueError("null_trial_grid depth_flux must be 0.0 for every row.")

    rows: list[dict[str, Any]] = []
    total = len(null_trial_grid)
    for position, (_, trial) in enumerate(null_trial_grid.iterrows(), start=1):
        key = str(trial.get("sky_position_key", ""))
        try:
            result = run_single_target_null_bls_trial(
                window=windows_by_position.get(key),
                trial=trial,
                periods=periods,
                durations=durations,
                objective=objective,
                method=method,
                oversample=oversample,
                time_zero=time_zero,
            )
        except Exception as exc:  # noqa: BLE001 - row-level isolation.
            result = trial.to_dict()
            result.update(
                {
                    "best_period_days": np.nan,
                    "best_duration_days": np.nan,
                    "best_transit_time_days": np.nan,
                    "best_depth_flux": np.nan,
                    "best_power": np.nan,
                    "best_power_sde": np.nan,
                    "best_depth_snr": np.nan,
                    "expected_event_snr": 0.0,
                    "trial_status": "error",
                    "error_message": str(exc),
                    "is_null_trial": True,
                    "null_diagnostic_only": True,
                }
            )
        rows.append(result)
        if progress and (position == total or position % int(progress_every) == 0):
            print(f"Completed {position}/{total} Module 17 null BLS trials")

    return pd.DataFrame(rows)


def summarize_target_null_thresholds(
    null_results: pd.DataFrame,
    quantile_levels: Sequence[float] = (0.5, 0.9, 0.95, 0.99),
) -> pd.DataFrame:
    """Compute target-specific empirical null metric quantiles."""
    if null_results.empty:
        return pd.DataFrame()
    working = null_results.copy()
    if "trial_status" not in working.columns:
        working["trial_status"] = "ok"
    status = working["trial_status"].fillna("").astype(str)
    working["_ok"] = status.eq("ok")
    working["_skipped"] = status.str.startswith("skipped")
    working["_error"] = status.str.startswith("error")
    metric_columns = ("best_power_sde", "best_depth_snr", "best_power", "best_depth_flux")
    for column in metric_columns:
        if column not in working.columns:
            working[column] = np.nan
        working[column] = pd.to_numeric(working[column], errors="coerce")

    count_summary = (
        working.groupby(list(NULL_GROUP_COLUMNS), dropna=False)
        .agg(
            n_null_trials=("trial_id", "size"),
            n_successful_null_trials=("_ok", "sum"),
            n_skipped_null_trials=("_skipped", "sum"),
            n_error_null_trials=("_error", "sum"),
        )
        .reset_index()
    )
    rows: list[dict[str, Any]] = []
    successful = working.loc[working["_ok"]].copy()
    for group_values, group in successful.groupby(list(NULL_GROUP_COLUMNS), dropna=False):
        if not isinstance(group_values, tuple):
            group_values = (group_values,)
        row = dict(zip(NULL_GROUP_COLUMNS, group_values, strict=True))
        for metric in metric_columns:
            values = group[metric].to_numpy(dtype=float)
            for quantile in quantile_levels:
                row[f"{metric}_{_quantile_label(quantile)}"] = safe_quantile(
                    values,
                    quantile,
                )
        rows.append(row)

    thresholds = pd.DataFrame(rows)
    if thresholds.empty:
        return count_summary
    output = count_summary.merge(
        thresholds,
        on=list(NULL_GROUP_COLUMNS),
        how="left",
        validate="one_to_one",
    )
    for column in ("n_null_trials", "n_successful_null_trials", "n_skipped_null_trials", "n_error_null_trials"):
        output[column] = output[column].fillna(0).astype(int)
    return output.sort_values(["target_index"]).reset_index(drop=True)


def _threshold_columns_for_merge(null_thresholds: pd.DataFrame) -> pd.DataFrame:
    columns = list(NULL_GROUP_COLUMNS) + [
        "best_power_sde_q95",
        "best_power_sde_q99",
        "best_depth_snr_q95",
        "best_depth_snr_q99",
    ]
    available = [column for column in columns if column in null_thresholds.columns]
    return null_thresholds.loc[:, available].rename(
        columns={
            "best_power_sde_q95": "target_null_sde_threshold_q95",
            "best_power_sde_q99": "target_null_sde_threshold_q99",
            "best_depth_snr_q95": "target_null_depth_snr_threshold_q95",
            "best_depth_snr_q99": "target_null_depth_snr_threshold_q99",
        }
    )


def apply_target_null_thresholds_to_recovery(
    recovery_results: pd.DataFrame,
    null_thresholds: pd.DataFrame,
    sde_quantile: float = 0.99,
    depth_snr_quantile: float = 0.99,
    require_primary_period_recovery: bool = True,
) -> pd.DataFrame:
    """Apply target-specific null thresholds to Module 16 recovery rows."""
    before_rows = len(recovery_results)
    thresholds = _threshold_columns_for_merge(null_thresholds)
    if "target_index" in recovery_results.columns and "target_index" in thresholds.columns:
        merge_columns = ["target_index"]
    elif "target_id" in recovery_results.columns and "target_id" in thresholds.columns:
        merge_columns = ["target_id"]
    else:
        merge_columns = ["target_name"]

    output = recovery_results.copy().merge(
        thresholds.drop(
            columns=[
                column
                for column in ("target_id", "target_name", "ra_deg", "dec_deg", "gaia_g_mag", "color_bin")
                if column in thresholds.columns and column not in merge_columns
            ],
            errors="ignore",
        ),
        on=merge_columns,
        how="left",
        validate="many_to_one",
    )
    if len(output) != before_rows:
        raise ValueError("Threshold merge changed recovery row count.")

    for column in (
        "best_power_sde",
        "best_depth_snr",
        "target_null_sde_threshold_q95",
        "target_null_sde_threshold_q99",
        "target_null_depth_snr_threshold_q95",
        "target_null_depth_snr_threshold_q99",
    ):
        if column not in output.columns:
            output[column] = np.nan
        output[column] = pd.to_numeric(output[column], errors="coerce")

    output["missing_threshold_flag"] = (
        output["target_null_sde_threshold_q99"].isna()
        | output["target_null_depth_snr_threshold_q99"].isna()
    )
    output["passes_target_null_sde_q99"] = (
        output["best_power_sde"] >= output["target_null_sde_threshold_q99"]
    ).fillna(False)
    output["passes_target_null_depth_snr_q99"] = (
        output["best_depth_snr"] >= output["target_null_depth_snr_threshold_q99"]
    ).fillna(False)
    output["passes_target_null_both_q99"] = (
        output["passes_target_null_sde_q99"]
        & output["passes_target_null_depth_snr_q99"]
    )
    output["passes_target_null_sde_q95"] = (
        output["best_power_sde"] >= output["target_null_sde_threshold_q95"]
    ).fillna(False)
    output["passes_target_null_depth_snr_q95"] = (
        output["best_depth_snr"] >= output["target_null_depth_snr_threshold_q95"]
    ).fillna(False)
    output["passes_target_null_both_q95"] = (
        output["passes_target_null_sde_q95"]
        & output["passes_target_null_depth_snr_q95"]
    )

    primary = output.get("period_recovered_within_tolerance", False)
    primary = primary.fillna(False).astype(bool) if isinstance(primary, pd.Series) else False
    alias = output.get("diagnostic_period_recovered_with_aliases", False)
    alias = alias.fillna(False).astype(bool) if isinstance(alias, pd.Series) else False
    status_ok = (
        output["trial_status"].fillna("").astype(str).eq("ok")
        if "trial_status" in output.columns
        else pd.Series(False, index=output.index)
    )
    if not require_primary_period_recovery:
        primary = pd.Series(True, index=output.index)

    output["primary_period_recovery_passes_q99_null"] = (
        status_ok & primary & output["passes_target_null_both_q99"]
    )
    output["alias_diagnostic_recovery_passes_q99_null"] = (
        status_ok & alias & output["passes_target_null_both_q99"]
    )
    output["primary_period_recovery_passes_q95_null"] = (
        status_ok & primary & output["passes_target_null_both_q95"]
    )
    return output


def summarize_thresholded_recovery_by_target(
    thresholded_results: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize thresholded Module 16 recovery rows by target."""
    if thresholded_results.empty:
        return pd.DataFrame()
    working = thresholded_results.copy()
    status_ok = working["trial_status"].fillna("").astype(str).eq("ok")
    working["_ok"] = status_ok
    working["_primary"] = working.get("period_recovered_within_tolerance", False).fillna(False).astype(bool) & status_ok
    working["_primary_q99"] = working.get("primary_period_recovery_passes_q99_null", False).fillna(False).astype(bool)
    working["_primary_q95"] = working.get("primary_period_recovery_passes_q95_null", False).fillna(False).astype(bool)
    working["_alias_q99"] = working.get("alias_diagnostic_recovery_passes_q99_null", False).fillna(False).astype(bool)
    for column in ("best_power_sde", "best_depth_snr"):
        if column not in working:
            working[column] = np.nan
        working[column] = pd.to_numeric(working[column], errors="coerce")

    group_columns = [
        column
        for column in (
            "target_index",
            "target_id",
            "target_name",
            "gaia_g_mag",
            "period_days",
            "duration_days",
            "depth_flux",
            "n_observations",
            "epoch_expected_event_snr",
            "phase_snr_median",
            "snr_screening_rank",
            "snr_screening_score",
        )
        if column in working.columns
    ]
    summary = (
        working.groupby(group_columns, dropna=False)
        .agg(
            n_trials=("trial_id", "size"),
            n_successful_trials=("_ok", "sum"),
            n_primary_period_recovered=("_primary", "sum"),
            n_primary_recovery_passes_q99_null=("_primary_q99", "sum"),
            n_primary_recovery_passes_q95_null=("_primary_q95", "sum"),
            n_alias_diagnostic_recovery_passes_q99_null=("_alias_q99", "sum"),
            median_best_power_sde=("best_power_sde", "median"),
            median_best_depth_snr=("best_depth_snr", "median"),
            target_null_sde_threshold_q99=("target_null_sde_threshold_q99", "first"),
            target_null_depth_snr_threshold_q99=("target_null_depth_snr_threshold_q99", "first"),
        )
        .reset_index()
    )
    summary["primary_recovery_fraction"] = (
        summary["n_primary_period_recovered"] / summary["n_trials"]
    )
    summary["primary_recovery_q99_null_fraction"] = (
        summary["n_primary_recovery_passes_q99_null"] / summary["n_trials"]
    )
    summary["primary_recovery_q95_null_fraction"] = (
        summary["n_primary_recovery_passes_q95_null"] / summary["n_trials"]
    )
    summary["alias_diagnostic_q99_null_fraction"] = (
        summary["n_alias_diagnostic_recovery_passes_q99_null"] / summary["n_trials"]
    )
    return summary.sort_values("snr_screening_rank").reset_index(drop=True)


def summarize_thresholded_recovery_by_snr_bin(
    thresholded_results: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize thresholded recovery by epoch expected-S/N bin."""
    working = thresholded_results.copy()
    snr = pd.to_numeric(working["epoch_expected_event_snr"], errors="coerce")
    working["epoch_expected_event_snr_bin"] = pd.cut(
        snr,
        bins=[0.0, 3.0, 5.0, 7.0, 10.0, np.inf],
        right=False,
        labels=["[0,3)", "[3,5)", "[5,7)", "[7,10)", ">=10"],
    )
    status_ok = working["trial_status"].fillna("").astype(str).eq("ok")
    working["_primary"] = working.get("period_recovered_within_tolerance", False).fillna(False).astype(bool) & status_ok
    working["_primary_q99"] = working.get("primary_period_recovery_passes_q99_null", False).fillna(False).astype(bool)
    summary = (
        working.groupby("epoch_expected_event_snr_bin", observed=False, dropna=False)
        .agg(
            n_trials=("trial_id", "size"),
            n_primary_period_recovered=("_primary", "sum"),
            n_primary_recovery_passes_q99_null=("_primary_q99", "sum"),
        )
        .reset_index()
    )
    summary["primary_recovery_fraction"] = (
        summary["n_primary_period_recovered"] / summary["n_trials"]
    )
    summary["primary_q99_null_fraction"] = (
        summary["n_primary_recovery_passes_q99_null"] / summary["n_trials"]
    )
    return summary


def summarize_thresholded_recovery_by_seed(
    thresholded_results: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize thresholded recovery by random seed."""
    working = thresholded_results.copy()
    status_ok = working["trial_status"].fillna("").astype(str).eq("ok")
    working["_primary"] = working.get("period_recovered_within_tolerance", False).fillna(False).astype(bool) & status_ok
    working["_primary_q99"] = working.get("primary_period_recovery_passes_q99_null", False).fillna(False).astype(bool)
    return (
        working.groupby("random_seed", dropna=False)
        .agg(
            n_trials=("trial_id", "size"),
            n_primary_period_recovered=("_primary", "sum"),
            n_primary_recovery_passes_q99_null=("_primary_q99", "sum"),
        )
        .reset_index()
        .assign(
            primary_recovery_fraction=lambda df: df["n_primary_period_recovered"] / df["n_trials"],
            primary_q99_null_fraction=lambda df: df["n_primary_recovery_passes_q99_null"] / df["n_trials"],
        )
    )


def select_threshold_case_studies(
    thresholded_results: pd.DataFrame,
    n_passing_q99: int = 3,
    n_period_recovered_failing_q99: int = 3,
) -> pd.DataFrame:
    """Select compact q99 pass/fail period-recovery case studies."""
    if thresholded_results.empty:
        return pd.DataFrame()
    working = thresholded_results.copy()
    primary = working.get("period_recovered_within_tolerance", False).fillna(False).astype(bool)
    q99 = working.get("primary_period_recovery_passes_q99_null", False).fillna(False).astype(bool)
    passing = (
        working.loc[primary & q99]
        .sort_values(["snr_screening_rank", "random_seed"])
        .drop_duplicates("target_index")
        .head(int(n_passing_q99))
        .copy()
    )
    passing["case_study_reason"] = "primary_period_recovered_passes_q99"
    failing = (
        working.loc[primary & (~q99)]
        .sort_values(["epoch_expected_event_snr", "snr_screening_rank"], ascending=[False, True])
        .drop_duplicates("target_index")
        .head(int(n_period_recovered_failing_q99))
        .copy()
    )
    failing["case_study_reason"] = "primary_period_recovered_fails_q99"
    return pd.concat([passing, failing], ignore_index=True)


def make_module17_summary_metrics(
    null_results: pd.DataFrame,
    null_thresholds: pd.DataFrame,
    thresholded_results: pd.DataFrame,
) -> pd.DataFrame:
    """Return one-row Module 17 summary metrics."""
    null_status = null_results["trial_status"].fillna("").astype(str)
    module16_status = thresholded_results["trial_status"].fillna("").astype(str)
    primary = (
        thresholded_results.get("period_recovered_within_tolerance", False)
        .fillna(False)
        .astype(bool)
        & module16_status.eq("ok")
    )
    q95 = thresholded_results.get("primary_period_recovery_passes_q95_null", False).fillna(False).astype(bool)
    q99 = thresholded_results.get("primary_period_recovery_passes_q99_null", False).fillna(False).astype(bool)
    alias_q99 = thresholded_results.get("alias_diagnostic_recovery_passes_q99_null", False).fillna(False).astype(bool)
    sde_q99 = pd.to_numeric(null_thresholds.get("best_power_sde_q99", np.nan), errors="coerce")
    depth_q99 = pd.to_numeric(null_thresholds.get("best_depth_snr_q99", np.nan), errors="coerce")
    n_recovery_rows = len(thresholded_results)
    return pd.DataFrame(
        [
            {
                "n_selected_targets": int(null_thresholds["target_index"].nunique()) if "target_index" in null_thresholds else 0,
                "n_null_trials": int(len(null_results)),
                "n_successful_null_trials": int(null_status.eq("ok").sum()),
                "n_skipped_null_trials": int(null_status.str.startswith("skipped").sum()),
                "n_error_null_trials": int(null_status.str.startswith("error").sum()),
                "n_module16_recovery_trials": int(n_recovery_rows),
                "n_module16_ok_trials": int(module16_status.eq("ok").sum()),
                "n_primary_period_recovered": int(primary.sum()),
                "primary_period_recovery_fraction": float(primary.sum() / n_recovery_rows) if n_recovery_rows else np.nan,
                "n_primary_recovery_passing_q95_null": int(q95.sum()),
                "primary_recovery_q95_null_fraction": float(q95.sum() / n_recovery_rows) if n_recovery_rows else np.nan,
                "n_primary_recovery_passing_q99_null": int(q99.sum()),
                "primary_recovery_q99_null_fraction": float(q99.sum() / n_recovery_rows) if n_recovery_rows else np.nan,
                "n_targets_with_primary_q99_passing_recovery": int(
                    thresholded_results.loc[q99, "target_index"].nunique()
                    if "target_index" in thresholded_results
                    else 0
                ),
                "n_alias_diagnostic_q99_passing_recovery": int(alias_q99.sum()),
                "min_target_null_sde_q99": float(sde_q99.min(skipna=True)),
                "median_target_null_sde_q99": float(sde_q99.median(skipna=True)),
                "max_target_null_sde_q99": float(sde_q99.max(skipna=True)),
                "min_target_null_depth_snr_q99": float(depth_q99.min(skipna=True)),
                "median_target_null_depth_snr_q99": float(depth_q99.median(skipna=True)),
                "max_target_null_depth_snr_q99": float(depth_q99.max(skipna=True)),
            }
        ]
    )


__all__ = [
    "FORBIDDEN_DETECTION_COLUMNS",
    "_bool_sum",
    "_has_no_forbidden_detection_columns",
    "apply_target_null_thresholds_to_recovery",
    "build_target_null_trial_grid",
    "make_module17_summary_metrics",
    "run_single_target_null_bls_trial",
    "run_target_null_bls_grid",
    "safe_quantile",
    "select_threshold_case_studies",
    "summarize_target_null_thresholds",
    "summarize_thresholded_recovery_by_seed",
    "summarize_thresholded_recovery_by_snr_bin",
    "summarize_thresholded_recovery_by_target",
    "validate_null_threshold_targets",
]
