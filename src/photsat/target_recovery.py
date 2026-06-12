"""Limited target-level BLS recovery helpers for Module 16.

These utilities orchestrate catalogue-parameter synthetic light-curve recovery
for a small S/N-priority target subset. They reuse the existing light-curve and
BLS modules and intentionally do not run null thresholds or final detection
logic.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from photsat.fov import PhotSatFOV
from photsat.injection_recovery import run_single_injection_recovery_trial
from photsat.recovery import assess_period_recovery
from photsat.target_sampling import (
    compute_unique_position_windows,
    event_counts_for_epoch,
    make_unique_sky_positions,
    timestamp_days_from_window,
    validate_canonical_targets,
)

REQUIRED_PRIORITY_TARGET_COLUMNS = (
    "ra_deg",
    "dec_deg",
    "gaia_g_mag",
    "period_days",
    "duration_days",
    "depth_flux",
)

OPTIONAL_METADATA_COLUMNS = (
    "snr_screening_rank",
    "snr_screening_score",
    "epoch_expected_event_snr",
    "phase_snr_median",
    "n_observations",
    "epoch_n_in_event_points",
    "epoch_n_wide_in_event_points",
    "epoch_n_red_in_event_points",
)

FORBIDDEN_OUTPUT_COLUMNS = {
    "detected",
    "detection_probability",
    "final_detectability",
}


def _sky_position_key(ra_deg: float, dec_deg: float, round_decimals: int = 8) -> str:
    if not np.isfinite(ra_deg) or not np.isfinite(dec_deg):
        return "invalid_sky_position"
    return (
        f"ra={float(ra_deg):.{round_decimals}f}|"
        f"dec={float(dec_deg):.{round_decimals}f}"
    )


def _coerce_target_index(output: pd.DataFrame) -> pd.DataFrame:
    if "target_index" not in output.columns:
        output.insert(0, "target_index", np.arange(len(output), dtype=int))
        return output
    target_index = pd.to_numeric(output["target_index"], errors="coerce")
    missing = target_index.isna()
    if missing.any():
        target_index.loc[missing] = np.arange(len(output))[missing]
    output["target_index"] = target_index.astype(int)
    return output


def validate_priority_recovery_targets(targets: pd.DataFrame) -> pd.DataFrame:
    """Normalize Module 15 priority targets for Module 16 recovery trials."""
    missing = [
        column for column in REQUIRED_PRIORITY_TARGET_COLUMNS if column not in targets
    ]
    if missing:
        raise ValueError(f"Missing required priority target columns: {missing}")
    if "target_id" not in targets.columns and "target_name" not in targets.columns:
        raise ValueError("targets must contain either target_id or target_name.")

    output = targets.copy().reset_index(drop=True)
    output = _coerce_target_index(output)
    if "target_id" not in output.columns:
        output["target_id"] = output["target_name"].fillna("").astype(str)
    if "target_name" not in output.columns:
        output["target_name"] = output["target_id"].fillna("").astype(str)
    empty_target_id = output["target_id"].fillna("").astype(str).str.strip().eq("")
    output.loc[empty_target_id, "target_id"] = (
        "target_" + output.loc[empty_target_id, "target_index"].astype(str)
    )

    for column in REQUIRED_PRIORITY_TARGET_COLUMNS:
        output[column] = pd.to_numeric(output[column], errors="coerce")
    for column in OPTIONAL_METADATA_COLUMNS:
        if column not in output.columns:
            output[column] = np.nan
        output[column] = pd.to_numeric(output[column], errors="coerce")

    if "epoch_projected_epoch_days_relative_to_time_zero" in output.columns:
        output["epoch_days"] = pd.to_numeric(
            output["epoch_projected_epoch_days_relative_to_time_zero"],
            errors="coerce",
        )
    elif "epoch_days_relative_to_time_zero" in output.columns:
        output["epoch_days"] = pd.to_numeric(
            output["epoch_days_relative_to_time_zero"],
            errors="coerce",
        )
    else:
        output["epoch_days"] = np.nan

    if "color_bin" not in output.columns:
        output["color_bin"] = "solar"
        output["module16_color_note"] = "solar color_bin fallback"
    else:
        output["color_bin"] = output["color_bin"].fillna("solar").astype(str)
        output["module16_color_note"] = ""

    if "sky_position_key" not in output.columns:
        output["sky_position_key"] = [
            _sky_position_key(ra, dec)
            for ra, dec in zip(output["ra_deg"], output["dec_deg"], strict=True)
        ]

    output["module16_target_id"] = [
        f"module16_target_{i:03d}" for i in range(len(output))
    ]
    output["valid_module16_inputs"] = (
        np.isfinite(output["ra_deg"])
        & np.isfinite(output["dec_deg"])
        & np.isfinite(output["gaia_g_mag"])
        & np.isfinite(output["period_days"])
        & np.isfinite(output["duration_days"])
        & np.isfinite(output["depth_flux"])
        & np.isfinite(output["epoch_days"])
        & (output["period_days"] > 0.0)
        & (output["duration_days"] > 0.0)
        & (output["depth_flux"] > 0.0)
        & (output["duration_days"] < output["period_days"])
    )
    output["module16_input_flags"] = ""
    output.loc[~np.isfinite(output["epoch_days"]), "module16_input_flags"] = (
        "missing_epoch"
    )
    output.loc[output["depth_flux"] <= 0.0, "module16_input_flags"] = (
        output["module16_input_flags"].astype(str) + "|invalid_depth"
    ).str.strip("|")
    output.loc[output["duration_days"] >= output["period_days"], "module16_input_flags"] = (
        output["module16_input_flags"].astype(str) + "|invalid_duration"
    ).str.strip("|")
    output.loc[output["module16_input_flags"].eq(""), "module16_input_flags"] = "ok"

    return output


def build_target_recovery_trial_grid(
    targets: pd.DataFrame,
    random_seeds: Sequence[int],
) -> pd.DataFrame:
    """Return one recovery trial per priority target and random seed."""
    targets = validate_priority_recovery_targets(targets)
    seeds = [int(seed) for seed in random_seeds]
    if not seeds:
        raise ValueError("random_seeds must contain at least one seed.")

    rows: list[dict[str, Any]] = []
    trial_id = 0
    for _, target in targets.iterrows():
        for seed in seeds:
            row = {
                "module16_trial_id": f"module16_trial_{trial_id:05d}",
                "trial_id": trial_id,
                "target_index": int(target["target_index"]),
                "target_id": target["target_id"],
                "target_name": target["target_name"],
                "module16_target_id": target["module16_target_id"],
                "ra_deg": float(target["ra_deg"]),
                "dec_deg": float(target["dec_deg"]),
                "sky_position_key": target["sky_position_key"],
                "gaia_g_mag": float(target["gaia_g_mag"]),
                "color_bin": str(target["color_bin"]),
                "period_days": float(target["period_days"]),
                "duration_days": float(target["duration_days"]),
                "depth_flux": float(target["depth_flux"]),
                "epoch_days": float(target["epoch_days"]),
                "random_seed": seed,
                "snr_screening_rank": target.get("snr_screening_rank", np.nan),
                "snr_screening_score": target.get("snr_screening_score", np.nan),
                "epoch_expected_event_snr": target.get(
                    "epoch_expected_event_snr", np.nan
                ),
                "phase_snr_median": target.get("phase_snr_median", np.nan),
                "n_observations": target.get("n_observations", np.nan),
                "epoch_n_in_event_points": target.get(
                    "epoch_n_in_event_points", np.nan
                ),
                "epoch_n_wide_in_event_points": target.get(
                    "epoch_n_wide_in_event_points", np.nan
                ),
                "epoch_n_red_in_event_points": target.get(
                    "epoch_n_red_in_event_points", np.nan
                ),
                "valid_module16_inputs": bool(target.get("valid_module16_inputs")),
                "module16_input_flags": target.get("module16_input_flags", ""),
            }
            rows.append(row)
            trial_id += 1

    return pd.DataFrame(rows)


def compute_windows_for_recovery_targets(
    pointing: pd.DataFrame,
    targets: pd.DataFrame,
    fov_model: PhotSatFOV,
) -> dict[str, pd.DataFrame]:
    """Compute PhotSatFOV windows for unique selected target positions."""
    unique_positions = make_unique_sky_positions(
        validate_canonical_targets(targets),
        round_decimals=8,
    )
    return compute_unique_position_windows(
        pointing=pointing,
        unique_positions=unique_positions,
        fov_model=fov_model,
    )


def _empty_bls_result() -> dict[str, Any]:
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
        "expected_event_snr": np.nan,
        "n_in_event_points": np.nan,
        "n_wide_in_event_points": np.nan,
        "n_red_in_event_points": np.nan,
    }


def _trial_dict(trial: pd.Series | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(trial, pd.Series):
        return trial.to_dict()
    return dict(trial)


def _metadata_from_trial(trial: Mapping[str, Any]) -> dict[str, Any]:
    metadata = dict(trial)
    for column in (
        "trial_id",
        "target_index",
        "random_seed",
        "snr_screening_rank",
        "n_observations",
        "epoch_n_in_event_points",
        "epoch_n_wide_in_event_points",
        "epoch_n_red_in_event_points",
    ):
        if column in metadata and pd.notna(metadata[column]):
            metadata[column] = int(metadata[column])
    return metadata


def run_single_target_recovery_trial(
    window: pd.DataFrame | None,
    trial: pd.Series | Mapping[str, Any],
    periods: np.ndarray,
    durations: np.ndarray,
    objective: str,
    method: str,
    oversample: int,
    tolerance_fraction: float,
    allowed_alias_factors: Sequence[float],
    time_zero: pd.Timestamp,
    min_in_event_points: int | None = 1,
) -> dict[str, Any]:
    """Run one Module 16 target recovery trial with row-level failure handling."""
    trial_row = _trial_dict(trial)
    result = _metadata_from_trial(trial_row)

    if window is None:
        result.update(_empty_bls_result())
        result["trial_status"] = "error_missing_window"
        result["error_message"] = "Missing PhotSatFOV window for sky_position_key."
        return result

    if window.empty:
        result.update(_empty_bls_result())
        result["trial_status"] = "skipped_no_observations"
        result["error_message"] = ""
        return result

    if not np.isfinite(float(trial_row.get("epoch_days", np.nan))):
        result.update(_empty_bls_result())
        result["trial_status"] = "skipped_missing_epoch"
        result["error_message"] = ""
        return result

    try:
        pre_counts = event_counts_for_epoch(
            time_days=timestamp_days_from_window(window, time_zero=time_zero),
            bands=window.sort_values("timestamp")["photsat_band"].to_numpy(),
            period_days=float(trial_row["period_days"]),
            duration_days=float(trial_row["duration_days"]),
            epoch_days=float(trial_row["epoch_days"]),
        )
        if (
            min_in_event_points is not None
            and pre_counts["n_in_event_points"] < int(min_in_event_points)
        ):
            result.update(_empty_bls_result())
            result.update(
                {
                    "n_in_event_points": pre_counts["n_in_event_points"],
                    "n_wide_in_event_points": pre_counts[
                        "n_wide_in_event_points"
                    ],
                    "n_red_in_event_points": pre_counts["n_red_in_event_points"],
                    "trial_status": "skipped_insufficient_in_event_points",
                    "error_message": "",
                }
            )
            return result

        trial_result = run_single_injection_recovery_trial(
            observations=window,
            trial=trial_row,
            periods=periods,
            durations=durations,
            objective=objective,
            method=method,
            oversample=oversample,
            tolerance_fraction=tolerance_fraction,
            allowed_alias_factors=allowed_alias_factors,
            time_zero=time_zero,
            min_in_event_points=min_in_event_points,
        )
        result.update(trial_result)
        result["trial_status"] = trial_result.get("trial_status", "ok")
        result["error_message"] = trial_result.get("error_message", "")
    except Exception as exc:  # noqa: BLE001 - deliberate trial-level isolation.
        result.update(_empty_bls_result())
        result["trial_status"] = "error"
        result["error_message"] = str(exc)

    return result


def run_target_recovery_grid(
    trial_grid: pd.DataFrame,
    windows_by_position: Mapping[str, pd.DataFrame],
    periods: np.ndarray,
    durations: np.ndarray,
    objective: str = "snr",
    method: str = "fast",
    oversample: int = 10,
    tolerance_fraction: float = 0.02,
    allowed_alias_factors: Sequence[float] = (1.0,),
    time_zero: pd.Timestamp = pd.Timestamp("2028-01-01"),
    min_in_event_points: int | None = 1,
    progress: bool = False,
    progress_every: int = 10,
) -> pd.DataFrame:
    """Run Module 16 recovery for a limited target trial grid."""
    if trial_grid.empty:
        raise ValueError("trial_grid must contain at least one row.")

    rows: list[dict[str, Any]] = []
    total = len(trial_grid)
    for index, (_, trial) in enumerate(trial_grid.iterrows(), start=1):
        key = str(trial.get("sky_position_key", ""))
        rows.append(
            run_single_target_recovery_trial(
                window=windows_by_position.get(key),
                trial=trial,
                periods=periods,
                durations=durations,
                objective=objective,
                method=method,
                oversample=oversample,
                tolerance_fraction=tolerance_fraction,
                allowed_alias_factors=allowed_alias_factors,
                time_zero=time_zero,
                min_in_event_points=min_in_event_points,
            )
        )
        if progress and (index == total or index % int(progress_every) == 0):
            print(f"Completed {index}/{total} Module 16 recovery trials")

    return pd.DataFrame(rows)


def add_alias_diagnostic_recovery_flags(
    results: pd.DataFrame,
    diagnostic_alias_factors: Sequence[float] = (0.5, 1.0, 2.0),
    tolerance_fraction: float = 0.02,
) -> pd.DataFrame:
    """Add diagnostic alias-period recovery flags without altering primary flags."""
    output = results.copy()
    factors = tuple(float(factor) for factor in diagnostic_alias_factors)
    rows: list[dict[str, Any]] = []
    for _, row in output.iterrows():
        try:
            diagnostics = assess_period_recovery(
                recovered_period_days=float(row["best_period_days"]),
                injected_period_days=float(row["period_days"]),
                tolerance_fraction=tolerance_fraction,
                allowed_alias_factors=factors,
            )
        except Exception:
            diagnostics = {
                "matched_alias_factor": np.nan,
                "period_fractional_error": np.nan,
                "period_recovered_within_tolerance": False,
            }
        rows.append(
            {
                "diagnostic_alias_factors": ",".join(f"{factor:g}" for factor in factors),
                "diagnostic_matched_alias_factor": diagnostics[
                    "matched_alias_factor"
                ],
                "diagnostic_period_fractional_error": diagnostics[
                    "period_fractional_error"
                ],
                "diagnostic_period_recovered_with_aliases": bool(
                    diagnostics["period_recovered_within_tolerance"]
                ),
            }
        )
    diagnostic = pd.DataFrame(rows, index=output.index)
    return pd.concat([output, diagnostic], axis=1)


def _status_series(results: pd.DataFrame) -> pd.Series:
    if "trial_status" not in results.columns:
        return pd.Series("ok", index=results.index)
    return results["trial_status"].fillna("").astype(str)


def summarize_target_recovery(results: pd.DataFrame) -> pd.DataFrame:
    """Summarize Module 16 recovery results by target."""
    if results.empty:
        return pd.DataFrame()
    working = results.copy()
    status = _status_series(working)
    working["_ok"] = status.eq("ok")
    working["_skipped"] = status.str.startswith("skipped")
    working["_error"] = status.str.startswith("error")
    working["_primary_recovered"] = (
        working.get("period_recovered_within_tolerance", False)
        .fillna(False)
        .astype(bool)
        & working["_ok"]
    )
    working["_alias_recovered"] = (
        working.get("diagnostic_period_recovered_with_aliases", False)
        .fillna(False)
        .astype(bool)
        & working["_ok"]
    )

    for column in (
        "best_period_days",
        "best_power_sde",
        "best_depth_snr",
        "expected_event_snr",
        "n_in_event_points",
    ):
        if column not in working.columns:
            working[column] = np.nan
        working[column] = pd.to_numeric(working[column], errors="coerce")

    metadata_columns = [
        "target_index",
        "target_id",
        "target_name",
        "ra_deg",
        "dec_deg",
        "gaia_g_mag",
        "period_days",
        "duration_days",
        "depth_flux",
        "n_observations",
        "epoch_expected_event_snr",
        "phase_snr_median",
        "snr_screening_rank",
        "snr_screening_score",
    ]
    group_columns = [column for column in metadata_columns if column in working.columns]
    summary = (
        working.groupby(group_columns, dropna=False)
        .agg(
            n_trials=("trial_id", "size"),
            n_successful_trials=("_ok", "sum"),
            n_skipped_trials=("_skipped", "sum"),
            n_error_trials=("_error", "sum"),
            n_period_recovered=("_primary_recovered", "sum"),
            n_alias_diagnostic_recovered=("_alias_recovered", "sum"),
            median_best_period_days=("best_period_days", "median"),
            median_best_power_sde=("best_power_sde", "median"),
            median_best_depth_snr=("best_depth_snr", "median"),
            median_expected_event_snr=("expected_event_snr", "median"),
            median_n_in_event_points=("n_in_event_points", "median"),
        )
        .reset_index()
    )
    summary["recovery_fraction"] = (
        summary["n_period_recovered"] / summary["n_trials"]
    )
    summary["alias_diagnostic_recovery_fraction"] = (
        summary["n_alias_diagnostic_recovered"] / summary["n_trials"]
    )
    return summary.sort_values("snr_screening_rank").reset_index(drop=True)


def summarize_recovery_by_seed(results: pd.DataFrame) -> pd.DataFrame:
    """Summarize Module 16 recovery results by random seed."""
    if results.empty:
        return pd.DataFrame()
    working = results.copy()
    status = _status_series(working)
    working["_ok"] = status.eq("ok")
    working["_primary_recovered"] = (
        working.get("period_recovered_within_tolerance", False)
        .fillna(False)
        .astype(bool)
        & working["_ok"]
    )
    return (
        working.groupby("random_seed", dropna=False)
        .agg(
            n_trials=("trial_id", "size"),
            n_successful_trials=("_ok", "sum"),
            n_period_recovered=("_primary_recovered", "sum"),
        )
        .reset_index()
        .assign(
            recovery_fraction=lambda df: df["n_period_recovered"] / df["n_trials"]
        )
    )


def summarize_recovery_by_snr_bin(results: pd.DataFrame) -> pd.DataFrame:
    """Summarize recovery by Module 15 epoch expected-S/N bins."""
    if results.empty:
        return pd.DataFrame()
    working = results.copy()
    snr = pd.to_numeric(working["epoch_expected_event_snr"], errors="coerce")
    working["epoch_expected_event_snr_bin"] = pd.cut(
        snr,
        bins=[0.0, 3.0, 5.0, 7.0, 10.0, np.inf],
        right=False,
        labels=["[0,3)", "[3,5)", "[5,7)", "[7,10)", ">=10"],
    )
    status = _status_series(working)
    working["_ok"] = status.eq("ok")
    working["_primary_recovered"] = (
        working.get("period_recovered_within_tolerance", False)
        .fillna(False)
        .astype(bool)
        & working["_ok"]
    )
    return (
        working.groupby("epoch_expected_event_snr_bin", observed=False, dropna=False)
        .agg(
            n_trials=("trial_id", "size"),
            n_successful_trials=("_ok", "sum"),
            n_period_recovered=("_primary_recovered", "sum"),
        )
        .reset_index()
        .assign(
            recovery_fraction=lambda df: np.where(
                df["n_trials"] > 0,
                df["n_period_recovered"] / df["n_trials"],
                np.nan,
            )
        )
    )


def select_case_study_trials(
    results: pd.DataFrame,
    n_recovered: int = 3,
    n_nonrecovered_high_snr: int = 3,
) -> pd.DataFrame:
    """Select a compact set of recovered and high-S/N nonrecovered trials."""
    if results.empty:
        return pd.DataFrame()
    working = results.copy()
    ok = _status_series(working).eq("ok")
    recovered = working.get("period_recovered_within_tolerance", False).fillna(False).astype(bool)
    recovered_rows = (
        working.loc[ok & recovered]
        .sort_values(["snr_screening_rank", "random_seed"])
        .drop_duplicates("target_index")
        .head(int(n_recovered))
        .copy()
    )
    recovered_rows["case_study_reason"] = "primary_recovered"

    high_snr_non = (
        working.loc[
            ok
            & (~recovered)
            & (pd.to_numeric(working["epoch_expected_event_snr"], errors="coerce") >= 5.0)
        ]
        .sort_values(["epoch_expected_event_snr", "snr_screening_rank"], ascending=[False, True])
        .drop_duplicates("target_index")
        .head(int(n_nonrecovered_high_snr))
        .copy()
    )
    high_snr_non["case_study_reason"] = "high_snr_nonrecovered"
    return pd.concat([recovered_rows, high_snr_non], ignore_index=True)


def make_recovery_summary_metrics(
    results: pd.DataFrame,
    target_summary: pd.DataFrame,
) -> pd.DataFrame:
    """Return a one-row Module 16 recovery metrics table."""
    status = _status_series(results)
    ok = status.eq("ok")
    skipped = status.str.startswith("skipped")
    errors = status.str.startswith("error")
    primary = (
        results.get("period_recovered_within_tolerance", False)
        .fillna(False)
        .astype(bool)
        & ok
    )
    alias = (
        results.get("diagnostic_period_recovered_with_aliases", False)
        .fillna(False)
        .astype(bool)
        & ok
    )
    n_trials = len(results)
    return pd.DataFrame(
        [
            {
                "n_selected_targets": int(len(target_summary)),
                "n_trials": int(n_trials),
                "n_ok_trials": int(ok.sum()),
                "n_skipped_trials": int(skipped.sum()),
                "n_error_trials": int(errors.sum()),
                "n_primary_period_recovered": int(primary.sum()),
                "primary_period_recovery_fraction": (
                    float(primary.sum() / n_trials) if n_trials else np.nan
                ),
                "n_alias_diagnostic_recovered": int(alias.sum()),
                "alias_diagnostic_recovery_fraction": (
                    float(alias.sum() / n_trials) if n_trials else np.nan
                ),
                "n_targets_with_primary_recovery": int(
                    results.loc[primary, "target_index"].nunique()
                    if "target_index" in results
                    else 0
                ),
                "n_targets_with_alias_diagnostic_recovery": int(
                    results.loc[alias, "target_index"].nunique()
                    if "target_index" in results
                    else 0
                ),
                "median_epoch_expected_snr_selected": float(
                    pd.to_numeric(
                        target_summary.get("epoch_expected_event_snr", np.nan),
                        errors="coerce",
                    ).median()
                ),
                "median_phase_snr_median_selected": float(
                    pd.to_numeric(
                        target_summary.get("phase_snr_median", np.nan),
                        errors="coerce",
                    ).median()
                ),
            }
        ]
    )


__all__ = [
    "FORBIDDEN_OUTPUT_COLUMNS",
    "add_alias_diagnostic_recovery_flags",
    "build_target_recovery_trial_grid",
    "compute_windows_for_recovery_targets",
    "make_recovery_summary_metrics",
    "run_single_target_recovery_trial",
    "run_target_recovery_grid",
    "select_case_study_trials",
    "summarize_recovery_by_seed",
    "summarize_recovery_by_snr_bin",
    "summarize_target_recovery",
    "validate_priority_recovery_targets",
]
