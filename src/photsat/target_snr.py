"""Expected event-S/N screening helpers for real catalogue targets.

Module 15 uses these utilities to combine real target parameters, Module 14
event sampling counts, and the Module 6 WIDE/RED noise model. The functions are
analytic screening diagnostics only: they do not generate synthetic flux, run
BLS, or apply null thresholds.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from photsat.noise import photometric_sigma_flux_fraction_for_bands
from photsat.target_sampling import timestamp_days_from_window

REQUIRED_TARGET_SNR_COLUMNS = (
    "gaia_g_mag",
    "depth_flux",
    "period_days",
    "duration_days",
)

SNR_QUALITY_FLAG_COLUMNS = (
    "missing_gaia_g",
    "missing_depth",
    "invalid_depth",
    "invalid_sigma",
    "no_observations",
    "no_epoch_event_points",
    "outside_noise_model_range",
    "used_solar_color_fallback",
)


def _empty_window() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": pd.Series(dtype="datetime64[ns]"),
            "photsat_band": pd.Series(dtype=str),
        }
    )


def _coerce_index(output: pd.DataFrame) -> pd.DataFrame:
    if "target_index" not in output.columns:
        output.insert(0, "target_index", np.arange(len(output), dtype=int))
        return output

    target_index = pd.to_numeric(output["target_index"], errors="coerce")
    missing_index = target_index.isna()
    if missing_index.any():
        target_index.loc[missing_index] = np.arange(len(output))[missing_index]
    output["target_index"] = target_index.astype(int)
    return output


def validate_target_snr_inputs(
    targets: pd.DataFrame,
    color_bin_default: str = "solar",
) -> pd.DataFrame:
    """Validate and normalize target-level S/N inputs without dropping rows."""
    missing = [column for column in REQUIRED_TARGET_SNR_COLUMNS if column not in targets]
    if missing:
        raise ValueError(f"Missing required target S/N columns: {missing}")

    if "target_id" not in targets.columns and "target_name" not in targets.columns:
        raise ValueError("targets must contain either target_id or target_name.")

    output = targets.copy().reset_index(drop=True)
    output = _coerce_index(output)

    if "target_id" not in output.columns:
        output["target_id"] = output["target_name"].fillna("").astype(str)
    if "target_name" not in output.columns:
        output["target_name"] = output["target_id"].fillna("").astype(str)

    empty_target_id = output["target_id"].fillna("").astype(str).str.strip().eq("")
    output.loc[empty_target_id, "target_id"] = (
        "target_" + output.loc[empty_target_id, "target_index"].astype(str)
    )

    for column in REQUIRED_TARGET_SNR_COLUMNS:
        output[column] = pd.to_numeric(output[column], errors="coerce")

    if "color_bin" not in output.columns:
        output["color_bin"] = str(color_bin_default)
        output["used_solar_color_fallback"] = str(color_bin_default).lower() == "solar"
    else:
        missing_color = output["color_bin"].fillna("").astype(str).str.strip().eq("")
        output["used_solar_color_fallback"] = missing_color
        output.loc[missing_color, "color_bin"] = str(color_bin_default)
        output["color_bin"] = output["color_bin"].astype(str).str.strip().str.lower()

    return output


def compute_band_fractional_uncertainties(
    gaia_g_mag: float,
    color_bin: str = "solar",
) -> dict[str, float]:
    """Return Module 6 WIDE and RED fractional flux uncertainties."""
    try:
        magnitude = float(gaia_g_mag)
    except (TypeError, ValueError):
        magnitude = np.nan

    if not np.isfinite(magnitude):
        return {"sigma_wide_frac": np.nan, "sigma_red_frac": np.nan}

    try:
        sigma = photometric_sigma_flux_fraction_for_bands(
            magnitude=magnitude,
            bands=np.array(["WIDE", "RED"], dtype=object),
            color_bin=str(color_bin or "solar"),
        )
    except (TypeError, ValueError):
        return {"sigma_wide_frac": np.nan, "sigma_red_frac": np.nan}

    sigma = np.asarray(sigma, dtype=float)
    return {
        "sigma_wide_frac": float(sigma[0]) if sigma.size > 0 else np.nan,
        "sigma_red_frac": float(sigma[1]) if sigma.size > 1 else np.nan,
    }


def expected_event_snr_from_band_counts(
    depth_flux: float,
    sigma_wide_frac: float,
    sigma_red_frac: float,
    n_wide_in_event_points: int | float,
    n_red_in_event_points: int | float,
) -> float:
    """Return analytic expected event S/N from WIDE/RED event-point counts."""
    depth = float(depth_flux) if pd.notna(depth_flux) else np.nan
    sigma_wide = float(sigma_wide_frac) if pd.notna(sigma_wide_frac) else np.nan
    sigma_red = float(sigma_red_frac) if pd.notna(sigma_red_frac) else np.nan
    n_wide = float(n_wide_in_event_points) if pd.notna(n_wide_in_event_points) else 0.0
    n_red = float(n_red_in_event_points) if pd.notna(n_red_in_event_points) else 0.0

    if n_wide < 0.0 or n_red < 0.0:
        return np.nan
    if n_wide + n_red == 0.0:
        return 0.0
    if not np.isfinite(depth) or depth <= 0.0:
        return np.nan
    if (
        not np.isfinite(sigma_wide)
        or not np.isfinite(sigma_red)
        or sigma_wide <= 0.0
        or sigma_red <= 0.0
    ):
        return np.nan

    inverse_variance_sum = n_wide / sigma_wide**2 + n_red / sigma_red**2
    return float(depth * np.sqrt(inverse_variance_sum))


def _first_existing(frame: pd.DataFrame, candidates: Sequence[str]) -> str | None:
    for column in candidates:
        if column in frame.columns:
            return column
    return None


def _get_numeric(frame: pd.DataFrame, candidates: Sequence[str], default=0.0) -> pd.Series:
    column = _first_existing(frame, candidates)
    if column is None:
        return pd.Series(default, index=frame.index, dtype=float)
    return pd.to_numeric(frame[column], errors="coerce")


def _quality_flags(row: Mapping[str, Any], event_prefix: str = "epoch") -> str:
    flags = []
    for column in SNR_QUALITY_FLAG_COLUMNS:
        if bool(row.get(column, False)):
            flags.append(column)
    if row.get(f"{event_prefix}_expected_event_snr", np.nan) == 0:
        flags.append("zero_expected_snr")
    if not flags:
        flags.append("ok")
    return "|".join(flags)


def add_epoch_projected_expected_snr(
    epoch_sampling_df: pd.DataFrame,
    color_bin_default: str = "solar",
    snr_thresholds: Sequence[float] = (3.0, 5.0, 7.0, 10.0),
) -> pd.DataFrame:
    """Add epoch-projected expected event S/N columns to one row per target."""
    targets = validate_target_snr_inputs(epoch_sampling_df, color_bin_default)
    n_wide = _get_numeric(targets, ["n_wide_in_event_points", "epoch_n_wide_in_event_points"])
    n_red = _get_numeric(targets, ["n_red_in_event_points", "epoch_n_red_in_event_points"])
    n_in = _get_numeric(targets, ["n_in_event_points", "epoch_n_in_event_points"])
    n_obs = _get_numeric(targets, ["n_observations", "epoch_n_observations"])

    rows: list[dict[str, Any]] = []
    for index, row in targets.iterrows():
        sigma = compute_band_fractional_uncertainties(
            gaia_g_mag=row["gaia_g_mag"],
            color_bin=row.get("color_bin", color_bin_default),
        )
        snr = expected_event_snr_from_band_counts(
            depth_flux=row["depth_flux"],
            sigma_wide_frac=sigma["sigma_wide_frac"],
            sigma_red_frac=sigma["sigma_red_frac"],
            n_wide_in_event_points=n_wide.loc[index],
            n_red_in_event_points=n_red.loc[index],
        )
        out = {
            "target_index": int(row["target_index"]),
            "target_id": row["target_id"],
            "target_name": row["target_name"],
            "gaia_g_mag": row["gaia_g_mag"],
            "color_bin": row.get("color_bin", color_bin_default),
            "depth_flux": row["depth_flux"],
            "period_days": row["period_days"],
            "duration_days": row["duration_days"],
            "n_observations": n_obs.loc[index],
            "epoch_n_in_event_points": n_in.loc[index],
            "epoch_n_wide_in_event_points": n_wide.loc[index],
            "epoch_n_red_in_event_points": n_red.loc[index],
            "sigma_wide_frac": sigma["sigma_wide_frac"],
            "sigma_red_frac": sigma["sigma_red_frac"],
            "epoch_expected_event_snr": snr,
            "missing_gaia_g": not np.isfinite(row["gaia_g_mag"]),
            "missing_depth": pd.isna(row["depth_flux"]),
            "invalid_depth": pd.notna(row["depth_flux"]) and row["depth_flux"] <= 0.0,
            "invalid_sigma": (
                not np.isfinite(sigma["sigma_wide_frac"])
                or not np.isfinite(sigma["sigma_red_frac"])
                or sigma["sigma_wide_frac"] <= 0.0
                or sigma["sigma_red_frac"] <= 0.0
            ),
            "no_observations": n_obs.loc[index] <= 0,
            "no_epoch_event_points": n_in.loc[index] <= 0,
            "outside_noise_model_range": False,
            "used_solar_color_fallback": bool(row.get("used_solar_color_fallback", False)),
        }
        for threshold in snr_thresholds:
            threshold_label = f"{float(threshold):g}".replace(".", "p")
            out[f"epoch_snr_ge{threshold_label}"] = bool(
                np.isfinite(snr) and snr >= float(threshold)
            )
        out["epoch_snr_quality_flags"] = _quality_flags(out, event_prefix="epoch")
        rows.append(out)

    return pd.DataFrame(rows)


def _bands_from_window(window: pd.DataFrame) -> np.ndarray:
    if window.empty or "photsat_band" not in window.columns:
        return np.array([], dtype=str)
    ordered = window.copy()
    if "timestamp" in ordered.columns:
        ordered["timestamp"] = pd.to_datetime(ordered["timestamp"], errors="coerce")
        ordered = ordered.sort_values("timestamp")
    return ordered["photsat_band"].fillna("").astype(str).to_numpy()


def _phase_band_counts(
    time_days: np.ndarray,
    bands: np.ndarray,
    period_days: float,
    duration_days: float,
    epoch_days: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if time_days.size == 0:
        zeros = np.zeros(epoch_days.size, dtype=int)
        return zeros, zeros.copy(), zeros.copy()

    offset = (
        (time_days[None, :] - epoch_days[:, None] + 0.5 * period_days) % period_days
    ) - 0.5 * period_days
    in_event = np.abs(offset) <= 0.5 * duration_days
    n_in = in_event.sum(axis=1).astype(int)
    n_wide = (in_event & (bands[None, :] == "WIDE")).sum(axis=1).astype(int)
    n_red = (in_event & (bands[None, :] == "RED")).sum(axis=1).astype(int)
    return n_in, n_wide, n_red


def safe_quantile(values: Sequence[float] | np.ndarray, q: float) -> float:
    """Return a finite-value quantile, or NaN for no finite values."""
    array = np.asarray(values, dtype=float)
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return np.nan
    return float(np.quantile(finite, q))


def event_counts_and_snr_for_random_phases(
    time_days: Sequence[float] | np.ndarray,
    bands: Sequence[str] | np.ndarray,
    period_days: float,
    duration_days: float,
    depth_flux: float,
    sigma_wide_frac: float,
    sigma_red_frac: float,
    n_random_phases: int,
    random_seed: int,
    snr_thresholds: Sequence[float] = (3.0, 5.0, 7.0, 10.0),
) -> dict[str, Any]:
    """Summarize expected S/N over random event phases for one target."""
    time_days = np.asarray(time_days, dtype=float).reshape(-1)
    bands = np.asarray(bands, dtype=str).reshape(-1)
    if bands.size != time_days.size:
        if bands.size == 0 and time_days.size == 0:
            bands = np.array([], dtype=str)
        else:
            raise ValueError("bands must have the same length as time_days.")

    n_random_phases = int(n_random_phases)
    if n_random_phases <= 0:
        raise ValueError("n_random_phases must be positive.")

    period_days = float(period_days) if pd.notna(period_days) else np.nan
    duration_days = float(duration_days) if pd.notna(duration_days) else np.nan
    if not np.isfinite(period_days) or period_days <= 0.0:
        period_days = np.nan
    if not np.isfinite(duration_days) or duration_days <= 0.0:
        duration_days = np.nan

    if np.isfinite(period_days) and np.isfinite(duration_days):
        rng = np.random.default_rng(int(random_seed))
        phase_fractions = rng.uniform(0.0, 1.0, size=n_random_phases)
        epoch_days = phase_fractions * period_days
        n_in, n_wide, n_red = _phase_band_counts(
            time_days=time_days,
            bands=bands,
            period_days=period_days,
            duration_days=duration_days,
            epoch_days=epoch_days,
        )
    else:
        n_in = np.zeros(n_random_phases, dtype=int)
        n_wide = np.zeros(n_random_phases, dtype=int)
        n_red = np.zeros(n_random_phases, dtype=int)

    snr_values = np.array(
        [
            expected_event_snr_from_band_counts(
                depth_flux=depth_flux,
                sigma_wide_frac=sigma_wide_frac,
                sigma_red_frac=sigma_red_frac,
                n_wide_in_event_points=wide,
                n_red_in_event_points=red,
            )
            for wide, red in zip(n_wide, n_red, strict=True)
        ],
        dtype=float,
    )

    finite_snr = snr_values[np.isfinite(snr_values)]
    row: dict[str, Any] = {
        "n_random_phases": n_random_phases,
        "phase_snr_mean": float(np.mean(finite_snr)) if finite_snr.size else np.nan,
        "phase_snr_median": safe_quantile(snr_values, 0.50),
        "phase_snr_q16": safe_quantile(snr_values, 0.16),
        "phase_snr_q84": safe_quantile(snr_values, 0.84),
        "phase_snr_q95": safe_quantile(snr_values, 0.95),
        "phase_snr_max": float(np.max(finite_snr)) if finite_snr.size else np.nan,
        "phase_fraction_ge1_event_point": float(np.mean(n_in >= 1)),
        "phase_fraction_ge3_event_points": float(np.mean(n_in >= 3)),
        "phase_fraction_ge5_event_points": float(np.mean(n_in >= 5)),
        "phase_mean_n_in_event_points": float(np.mean(n_in)),
        "phase_median_n_in_event_points": float(np.median(n_in)),
        "phase_mean_n_wide_in_event_points": float(np.mean(n_wide)),
        "phase_mean_n_red_in_event_points": float(np.mean(n_red)),
    }
    for threshold in snr_thresholds:
        threshold_label = f"{float(threshold):g}".replace(".", "p")
        row[f"phase_fraction_snr_ge{threshold_label}"] = float(
            np.mean(np.isfinite(snr_values) & (snr_values >= float(threshold)))
        )
    return row


def add_phase_averaged_expected_snr(
    targets_df: pd.DataFrame,
    windows_by_position: Mapping[str, pd.DataFrame],
    n_random_phases: int,
    random_seed: int,
    snr_thresholds: Sequence[float] = (3.0, 5.0, 7.0, 10.0),
    time_zero: str | pd.Timestamp = pd.Timestamp("2028-01-01 00:00:00"),
    color_bin_default: str = "solar",
) -> pd.DataFrame:
    """Add phase-averaged expected S/N diagnostics to one row per target."""
    targets = validate_target_snr_inputs(targets_df, color_bin_default)
    rows: list[dict[str, Any]] = []
    for target_position, row in targets.iterrows():
        sigma = compute_band_fractional_uncertainties(
            gaia_g_mag=row["gaia_g_mag"],
            color_bin=row.get("color_bin", color_bin_default),
        )
        key = str(row.get("sky_position_key", ""))
        window = windows_by_position.get(key, _empty_window())
        time_days = timestamp_days_from_window(window, time_zero=time_zero)
        bands = _bands_from_window(window)
        phase_seed = int(random_seed) + int(target_position)
        summary = event_counts_and_snr_for_random_phases(
            time_days=time_days,
            bands=bands,
            period_days=row["period_days"],
            duration_days=row["duration_days"],
            depth_flux=row["depth_flux"],
            sigma_wide_frac=sigma["sigma_wide_frac"],
            sigma_red_frac=sigma["sigma_red_frac"],
            n_random_phases=n_random_phases,
            random_seed=phase_seed,
            snr_thresholds=snr_thresholds,
        )
        summary.update(
            {
                "target_index": int(row["target_index"]),
                "target_id": row["target_id"],
                "target_name": row["target_name"],
                "gaia_g_mag": row["gaia_g_mag"],
                "color_bin": row.get("color_bin", color_bin_default),
                "depth_flux": row["depth_flux"],
                "period_days": row["period_days"],
                "duration_days": row["duration_days"],
                "sigma_wide_frac": sigma["sigma_wide_frac"],
                "sigma_red_frac": sigma["sigma_red_frac"],
                "random_seed": int(random_seed),
                "phase_random_seed_used": phase_seed,
            }
        )
        rows.append(summary)

    return pd.DataFrame(rows)


def combine_epoch_and_phase_snr(
    target_sampling_summary: pd.DataFrame,
    epoch_snr_df: pd.DataFrame,
    phase_snr_df: pd.DataFrame,
) -> pd.DataFrame:
    """Combine Module 14 sampling summary with epoch and phase expected S/N."""
    base = target_sampling_summary.copy()
    if "target_index" not in base.columns:
        base.insert(0, "target_index", np.arange(len(base), dtype=int))

    epoch_drop = [
        column
        for column in epoch_snr_df.columns
        if column in base.columns and column != "target_index"
    ]
    phase_drop = [
        column
        for column in phase_snr_df.columns
        if column in base.columns and column != "target_index"
    ]
    combined = base.merge(
        epoch_snr_df.drop(columns=epoch_drop, errors="ignore"),
        on="target_index",
        how="left",
        validate="one_to_one",
    )
    combined = combined.merge(
        phase_snr_df.drop(columns=phase_drop, errors="ignore"),
        on="target_index",
        how="left",
        validate="one_to_one",
    )
    return combined


def add_snr_screening_priority(summary_df: pd.DataFrame) -> pd.DataFrame:
    """Add transparent S/N screening score and rank.

    The score is for target prioritization only and is not a detection score.
    """
    output = summary_df.copy()
    epoch_snr = pd.to_numeric(output.get("epoch_expected_event_snr", np.nan), errors="coerce")
    phase_median = pd.to_numeric(output.get("phase_snr_median", np.nan), errors="coerce")
    phase_ge5 = pd.to_numeric(output.get("phase_fraction_snr_ge5", 0.0), errors="coerce").fillna(0.0)
    n_observations = pd.to_numeric(output.get("n_observations", 0.0), errors="coerce").fillna(0.0)
    depth_flux = pd.to_numeric(output.get("depth_flux", 0.0), errors="coerce").fillna(0.0)

    score = (
        0.50 * np.minimum(epoch_snr.fillna(0.0) / 10.0, 1.0)
        + 0.25 * np.minimum(phase_median.fillna(0.0) / 10.0, 1.0)
        + 0.15 * phase_ge5
        + 0.05 * np.minimum(np.log10(1.0 + n_observations) / 3.0, 1.0)
        + 0.05 * np.minimum(depth_flux / 0.01, 1.0)
    )
    score = score.where(n_observations > 0, 0.0)
    output["snr_screening_score"] = score.astype(float)
    output["snr_screening_rank"] = (
        output["snr_screening_score"].rank(method="first", ascending=False).astype(int)
    )
    output["snr_screen_epoch_ge3"] = epoch_snr >= 3.0
    output["snr_screen_epoch_ge5"] = epoch_snr >= 5.0
    output["snr_screen_epoch_ge7"] = epoch_snr >= 7.0
    output["snr_screen_epoch_ge10"] = epoch_snr >= 10.0
    output["snr_screen_phase_median_ge3"] = phase_median >= 3.0
    output["snr_screen_phase_median_ge5"] = phase_median >= 5.0
    output["snr_screen_phase_fraction_ge5_nonzero"] = phase_ge5 > 0.0
    return output.sort_values("snr_screening_rank").reset_index(drop=True)


def summarize_snr_screening(summary_df: pd.DataFrame) -> pd.DataFrame:
    """Return a one-row S/N screening summary."""
    frame = summary_df.copy()
    n_targets = len(frame)
    epoch_snr = pd.to_numeric(frame.get("epoch_expected_event_snr", np.nan), errors="coerce")
    phase_median = pd.to_numeric(frame.get("phase_snr_median", np.nan), errors="coerce")
    n_observations = pd.to_numeric(frame.get("n_observations", 0.0), errors="coerce").fillna(0.0)
    epoch_points = pd.to_numeric(frame.get("epoch_n_in_event_points", 0.0), errors="coerce").fillna(0.0)
    phase_ge5 = pd.to_numeric(frame.get("phase_fraction_snr_ge5", 0.0), errors="coerce").fillna(0.0)

    return pd.DataFrame(
        [
            {
                "n_targets": n_targets,
                "n_targets_with_observations": int((n_observations > 0).sum()),
                "n_targets_with_epoch_ge1_event_point": int((epoch_points >= 1).sum()),
                "n_targets_with_epoch_snr_ge3": int((epoch_snr >= 3.0).sum()),
                "n_targets_with_epoch_snr_ge5": int((epoch_snr >= 5.0).sum()),
                "n_targets_with_epoch_snr_ge7": int((epoch_snr >= 7.0).sum()),
                "n_targets_with_epoch_snr_ge10": int((epoch_snr >= 10.0).sum()),
                "n_targets_with_phase_median_snr_ge3": int((phase_median >= 3.0).sum()),
                "n_targets_with_phase_median_snr_ge5": int((phase_median >= 5.0).sum()),
                "n_targets_with_phase_fraction_snr_ge5_nonzero": int((phase_ge5 > 0.0).sum()),
                "median_epoch_expected_snr": float(epoch_snr.median(skipna=True)),
                "max_epoch_expected_snr": float(epoch_snr.max(skipna=True)),
                "median_phase_snr_median": float(phase_median.median(skipna=True)),
                "max_phase_snr_median": float(phase_median.max(skipna=True)),
            }
        ]
    )


def summarize_snr_quality_flags(summary_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize target S/N quality flags."""
    n_rows = len(summary_df)
    rows = []
    for column in SNR_QUALITY_FLAG_COLUMNS:
        if column in summary_df.columns:
            count = int(summary_df[column].fillna(False).astype(bool).sum())
        else:
            count = 0
        rows.append(
            {
                "quality_flag": column,
                "n_targets": count,
                "fraction_targets": count / n_rows if n_rows else np.nan,
            }
        )
    return pd.DataFrame(rows)


__all__ = [
    "REQUIRED_TARGET_SNR_COLUMNS",
    "SNR_QUALITY_FLAG_COLUMNS",
    "add_epoch_projected_expected_snr",
    "add_phase_averaged_expected_snr",
    "add_snr_screening_priority",
    "combine_epoch_and_phase_snr",
    "compute_band_fractional_uncertainties",
    "event_counts_and_snr_for_random_phases",
    "expected_event_snr_from_band_counts",
    "safe_quantile",
    "summarize_snr_quality_flags",
    "summarize_snr_screening",
    "validate_target_snr_inputs",
]
