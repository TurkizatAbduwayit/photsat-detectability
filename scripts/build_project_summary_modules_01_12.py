from __future__ import annotations

import json
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    from PIL import Image
except ImportError:  # pragma: no cover - optional report enhancement.
    Image = None


ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "outputs" / "reports"
SELECTED_FIGURE_DIR = REPORT_DIR / "figures_selected"
DOCS_DIR = ROOT / "docs"
TABLE_DIR = ROOT / "outputs" / "tables"
FIGURE_ROOT = ROOT / "outputs" / "figures"
EXPERIMENT_ROOT = ROOT / "outputs" / "experiments"


PROJECT_STRUCTURE_PATHS = [
    "src",
    "tests",
    "notebooks",
    "outputs",
    "outputs/tables",
    "outputs/figures",
    "README.md",
    "paper/notes.md",
    "paper/outline.md",
    "data/raw/pointing/2028.zip",
]


MODULES: list[dict[str, Any]] = [
    {
        "module_number": 1,
        "module_name": "Coordinate geometry",
        "role": "Coordinate transforms and angular geometry helpers.",
        "source_files": ["src/photsat/coordinates.py"],
        "test_files": ["tests/test_coordinates.py"],
        "notebook_files": [],
        "expected_table_outputs": [],
        "expected_figure_dirs": [],
    },
    {
        "module_number": 2,
        "module_name": "Pointing data I/O",
        "role": "Read and validate PhotSat pointing files.",
        "source_files": ["src/photsat/io.py"],
        "test_files": ["tests/test_io.py"],
        "notebook_files": [],
        "expected_table_outputs": [],
        "expected_figure_dirs": [],
    },
    {
        "module_number": 3,
        "module_name": "PhotSatFOV and observation windows",
        "role": "PhotSat FoV model and target observation-window extraction.",
        "source_files": ["src/photsat/fov.py", "src/photsat/window.py"],
        "test_files": ["tests/test_fov.py", "tests/test_window.py"],
        "notebook_files": [],
        "expected_table_outputs": [],
        "expected_figure_dirs": [],
    },
    {
        "module_number": 4,
        "module_name": "Single-target observation window",
        "role": "Sanity target PhotSatFOV observation-window summary.",
        "source_files": [],
        "test_files": [],
        "notebook_files": ["notebooks/01_observation_window_single_target.ipynb"],
        "expected_table_outputs": [
            "outputs/tables/module4_fov_geometry_parameters.csv",
            "outputs/tables/module4_single_target_band_counts.csv",
            "outputs/tables/module4_single_target_monthly_counts.csv",
            "outputs/tables/module4_single_target_summary.csv",
        ],
        "expected_figure_dirs": ["outputs/figures/module4"],
    },
    {
        "module_number": 5,
        "module_name": "Periodic event catch probability",
        "role": "Window-level periodic event timing and catch probability.",
        "source_files": ["src/photsat/events.py"],
        "test_files": ["tests/test_events.py"],
        "notebook_files": [
            "notebooks/02_periodic_event_catch_probability_single_target.ipynb"
        ],
        "expected_table_outputs": [
            "outputs/tables/module5_epoch_criteria_summary.csv",
            "outputs/tables/module5_period_grid_catch_probability_d6h.csv",
            "outputs/tables/module5_trial_event_summary.csv",
        ],
        "expected_figure_dirs": ["outputs/figures/module5"],
    },
    {
        "module_number": 6,
        "module_name": "PhotSat photometric noise model",
        "role": "Band-aware noise and event S/N calculations.",
        "source_files": ["src/photsat/noise.py"],
        "test_files": ["tests/test_noise.py"],
        "notebook_files": ["notebooks/03_photsat_noise_model.ipynb"],
        "expected_table_outputs": [
            "outputs/tables/module6_band_aware_depth_thresholds.csv",
            "outputs/tables/module6_band_aware_event_snr_grid.csv",
            "outputs/tables/module6_noise_coefficients.csv",
            "outputs/tables/module6_wide_red_noise_grid.csv",
        ],
        "expected_figure_dirs": ["outputs/figures/module6"],
    },
    {
        "module_number": 7,
        "module_name": "Synthetic noisy light-curve injection",
        "role": "Generate synthetic single-target PhotSat light curves.",
        "source_files": ["src/photsat/lightcurve.py"],
        "test_files": ["tests/test_lightcurve.py"],
        "notebook_files": [
            "notebooks/04_synthetic_light_curve_injection_single_target.ipynb"
        ],
        "expected_table_outputs": [
            "outputs/tables/module7_synthetic_light_curve_single_target.csv",
            "outputs/tables/module7_synthetic_light_curve_summary.csv",
        ],
        "expected_figure_dirs": ["outputs/figures/module7"],
    },
    {
        "module_number": 8,
        "module_name": "BLS recovery",
        "role": "Run BLS periodograms and assess period recovery.",
        "source_files": ["src/photsat/recovery.py"],
        "test_files": ["tests/test_recovery.py"],
        "notebook_files": ["notebooks/05_bls_recovery_single_target.ipynb"],
        "expected_table_outputs": [
            "outputs/tables/module8_bls_periodogram_single_target.csv",
            "outputs/tables/module8_bls_recovery_summary.csv",
            "outputs/tables/module8_bls_top_candidates.csv",
            "outputs/tables/module8_light_curve_with_bls_model.csv",
        ],
        "expected_figure_dirs": ["outputs/figures/module8"],
    },
    {
        "module_number": 9,
        "module_name": "Controlled injection-recovery grid",
        "role": "Single-target injection-recovery grid across event parameters.",
        "source_files": ["src/photsat/injection_recovery.py"],
        "test_files": ["tests/test_injection_recovery.py"],
        "notebook_files": ["notebooks/06_injection_recovery_grid_single_target.ipynb"],
        "expected_table_outputs": [
            "outputs/tables/module9_single_target_depth50_thresholds.csv",
            "outputs/tables/module9_single_target_depth90_thresholds.csv",
            "outputs/tables/module9_single_target_injection_recovery_trials.csv",
            "outputs/tables/module9_single_target_recovery_summary_grid.csv",
        ],
        "expected_figure_dirs": ["outputs/figures/module9"],
    },
    {
        "module_number": 10,
        "module_name": "Sky-position sampling",
        "role": "Representative sky-position windows and event sampling.",
        "source_files": ["src/photsat/sky_sampling.py"],
        "test_files": ["tests/test_sky_sampling.py"],
        "notebook_files": ["notebooks/07_sky_position_sampling.ipynb"],
        "expected_table_outputs": [
            "outputs/tables/module10_sky_position_grid.csv",
            "outputs/tables/module10_sky_position_window_summary.csv",
            "outputs/tables/module10_sky_position_event_sampling_epoch_grid.csv",
            "outputs/tables/module10_sky_position_event_sampling_summary.csv",
            "outputs/tables/module10_representative_positions.csv",
        ],
        "expected_figure_dirs": ["outputs/figures/module10"],
    },
    {
        "module_number": 11,
        "module_name": "Representative-position injection recovery",
        "role": "Injection-recovery across selected representative positions.",
        "source_files": ["src/photsat/position_recovery.py"],
        "test_files": ["tests/test_position_recovery.py"],
        "notebook_files": [
            "notebooks/08_representative_position_injection_recovery.ipynb"
        ],
        "expected_table_outputs": [
            "outputs/tables/module11_representative_position_window_summary_used.csv",
            "outputs/tables/module11_representative_position_trial_grid.csv",
            "outputs/tables/module11_representative_position_recovery_trials.csv",
            "outputs/tables/module11_representative_position_recovery_summary.csv",
            "outputs/tables/module11_representative_position_level_summary.csv",
            "outputs/tables/module11_representative_position_depth50_thresholds.csv",
            "outputs/tables/module11_representative_position_depth90_thresholds.csv",
        ],
        "expected_figure_dirs": ["outputs/figures/module11"],
    },
    {
        "module_number": 12,
        "module_name": "Null BLS false-alarm thresholds",
        "role": "Empirical no-signal BLS thresholds and stricter detection flags.",
        "source_files": ["src/photsat/null_thresholds.py"],
        "test_files": ["tests/test_null_thresholds.py"],
        "notebook_files": ["notebooks/09_bls_null_thresholds.ipynb"],
        "expected_table_outputs": [
            "outputs/tables/module12_representative_position_window_summary_used.csv",
            "outputs/tables/module12_null_trial_grid.csv",
            "outputs/tables/module12_null_bls_trials.csv",
            "outputs/tables/module12_null_bls_thresholds.csv",
            "outputs/tables/module12_representative_position_recovery_with_null_flags.csv",
            "outputs/tables/module12_detection_summary_with_null_thresholds.csv",
            "outputs/tables/module12_position_level_detection_summary.csv",
            "outputs/tables/module12_depth50_thresholds_with_null_detection.csv",
            "outputs/tables/module12_depth90_thresholds_with_null_detection.csv",
        ],
        "expected_figure_dirs": ["outputs/figures/module12"],
    },
]


SUPPLEMENTAL_EXPERIMENTS = [
    {
        "experiment_name": "module5_monte_carlo_duration_comparison",
        "experiment_path": "outputs/experiments/module5_monte_carlo_duration_comparison",
        "notebook_paths": [
            "notebooks/02b_periodic_event_catch_probability_monte_carlo_duration_comparison.ipynb"
        ],
        "notes": (
            "Module 5 timing diagnostic using Monte Carlo random phase sampling; "
            "not a baseline replacement."
        ),
    },
    {
        "experiment_name": "bright_g_depth10_duration_sweep",
        "experiment_path": "outputs/experiments/bright_g_depth10_duration_sweep",
        "notebook_paths": [
            "notebooks/07b_sky_position_sampling_bright_deep_duration_sweep.ipynb",
            "notebooks/08b_representative_position_injection_recovery_bright_deep_duration_sweep.ipynb",
            "notebooks/09b_bls_null_thresholds_bright_deep_duration_sweep.ipynb",
        ],
        "notes": (
            "Supplemental bright/deep/duration sensitivity diagnostics for "
            "Modules 10-12; not baseline replacement."
        ),
    },
    {
        "experiment_name": "g_magnitude_only_sweep",
        "experiment_path": "outputs/experiments/g_magnitude_only_sweep",
        "notebook_paths": ["notebooks/08c_g_magnitude_only_recovery_sweep.ipynb"],
        "notes": (
            "Supplemental Module 11 G-magnitude-only representative-position "
            "period-recovery diagnostic."
        ),
    },
]


SELECTED_FIGURES = [
    "outputs/figures/module10/representative_positions.png",
    "outputs/figures/module10/sky_position_n_observations.png",
    "outputs/figures/module10/sky_position_max_gap_days.png",
    "outputs/figures/module10/sky_position_event_catch_p30d_d6h.png",
    "outputs/figures/module11/overall_recovery_fraction_by_position.png",
    "outputs/figures/module11/recovery_fraction_position_period.png",
    "outputs/figures/module11/recovery_fraction_vs_expected_snr_by_position.png",
    "outputs/figures/module12/period_recovery_vs_null_threshold_detection.png",
    "outputs/figures/module12/recovery_sde_vs_null_threshold.png",
    "outputs/figures/module12/null_best_power_sde_distribution.png",
    "outputs/figures/module12/null_sde_q99_by_position.png",
    (
        "outputs/experiments/module5_monte_carlo_duration_comparison/figures/"
        "module5b_monte_carlo_catch_probability_duration_comparison_ge1.png"
    ),
    (
        "outputs/experiments/bright_g_depth10_duration_sweep/figures/module11/"
        "module11b_recovery_fraction_position_duration.png"
    ),
    (
        "outputs/experiments/bright_g_depth10_duration_sweep/figures/module11/"
        "module11b_recovery_fraction_position_magnitude.png"
    ),
    (
        "outputs/experiments/bright_g_depth10_duration_sweep/figures/module12/"
        "module12b_period_recovery_vs_null_threshold_detection.png"
    ),
    (
        "outputs/experiments/g_magnitude_only_sweep/figures/"
        "module11c_recovery_fraction_vs_g_magnitude.png"
    ),
]


CSV_READ_ERRORS: list[str] = []


def rel(path: Path | str) -> str:
    path = Path(path)
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def ensure_dirs() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    SELECTED_FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)


def list_join(values: list[str]) -> str:
    return "|".join(values)


def exists_status(paths: list[str], kind: str) -> tuple[str, list[str]]:
    if not paths:
        return "not_applicable", []

    missing = [path for path in paths if not (ROOT / path).exists()]
    if missing:
        return "false", missing

    if kind == "figure_dirs":
        empty_dirs = [
            path
            for path in paths
            if not any((ROOT / path).glob("*"))
        ]
        if empty_dirs:
            return "false", empty_dirs

    return "true", []


def module_status_report() -> pd.DataFrame:
    rows = []
    for module in MODULES:
        source_status, missing_source = exists_status(module["source_files"], "files")
        test_status, missing_tests = exists_status(module["test_files"], "files")
        notebook_status, missing_notebooks = exists_status(
            module["notebook_files"], "files"
        )
        table_status, missing_tables = exists_status(
            module["expected_table_outputs"], "files"
        )
        figure_status, missing_figures = exists_status(
            module["expected_figure_dirs"], "figure_dirs"
        )

        if source_status == "false":
            status = "missing_source"
        elif notebook_status == "false":
            status = "missing_notebook"
        elif table_status == "false" or figure_status == "false":
            status = "missing_outputs"
        elif test_status == "false":
            status = "partial"
        else:
            status = "complete"

        missing_notes = []
        if missing_source:
            missing_notes.append("missing source: " + list_join(missing_source))
        if missing_tests:
            missing_notes.append("missing tests: " + list_join(missing_tests))
        if missing_notebooks:
            missing_notes.append("missing notebooks: " + list_join(missing_notebooks))
        if missing_tables:
            missing_notes.append("missing tables: " + list_join(missing_tables))
        if missing_figures:
            missing_notes.append("missing/empty figure dirs: " + list_join(missing_figures))

        notes = "; ".join(missing_notes) if missing_notes else "Expected items present."
        if not module["expected_table_outputs"] and not module["expected_figure_dirs"]:
            notes += " No baseline output files are expected for this source-only module."

        rows.append(
            {
                "module_number": module["module_number"],
                "module_name": module["module_name"],
                "role": module["role"],
                "source_files": list_join(module["source_files"]),
                "test_files": list_join(module["test_files"]),
                "notebook_files": list_join(module["notebook_files"]),
                "expected_table_outputs": list_join(module["expected_table_outputs"]),
                "expected_figure_dirs": list_join(module["expected_figure_dirs"]),
                "source_files_exist": source_status,
                "tests_exist": test_status,
                "notebooks_exist": notebook_status,
                "tables_exist": table_status,
                "figures_exist": figure_status,
                "status": status,
                "notes": notes,
            }
        )

    return pd.DataFrame(rows)


def module_from_filename(filename: str) -> int | None:
    match = re.match(r"module(\d+)", filename)
    if not match:
        return None
    return int(match.group(1))


def read_csv_safely(path: Path) -> tuple[pd.DataFrame | None, str]:
    try:
        return pd.read_csv(path), ""
    except Exception as exc:  # noqa: BLE001 - report generation must continue.
        note = f"{type(exc).__name__}: {exc}"
        CSV_READ_ERRORS.append(f"{rel(path)}: {note}")
        return None, note


def file_modified_time(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds")


def baseline_table_manifest() -> pd.DataFrame:
    rows = []
    for path in sorted(TABLE_DIR.glob("module*.csv")):
        module = module_from_filename(path.name)
        frame, error = read_csv_safely(path)
        if frame is None:
            n_rows = np.nan
            n_columns = np.nan
            columns = ""
            notes = error
        else:
            n_rows = int(len(frame))
            n_columns = int(len(frame.columns))
            columns = list_join([str(column) for column in frame.columns])
            notes = ""

        rows.append(
            {
                "module": module,
                "table_path": rel(path),
                "filename": path.name,
                "exists": True,
                "n_rows": n_rows,
                "n_columns": n_columns,
                "columns": columns,
                "file_size_bytes": path.stat().st_size,
                "modified_time": file_modified_time(path),
                "notes": notes,
            }
        )

    return pd.DataFrame(rows)


def image_size(path: Path) -> tuple[float, float, str]:
    if Image is None:
        return np.nan, np.nan, "Pillow not available; image dimensions not read."

    try:
        with Image.open(path) as image:
            width, height = image.size
        return int(width), int(height), ""
    except Exception as exc:  # noqa: BLE001 - inventory must continue.
        return np.nan, np.nan, f"{type(exc).__name__}: {exc}"


def baseline_figure_manifest() -> pd.DataFrame:
    rows = []
    for module_number in range(1, 13):
        figure_dir = FIGURE_ROOT / f"module{module_number}"
        if not figure_dir.exists():
            continue
        for path in sorted(figure_dir.rglob("*")):
            if not path.is_file():
                continue
            width, height, note = image_size(path)
            rows.append(
                {
                    "module": module_number,
                    "figure_path": rel(path),
                    "filename": path.name,
                    "exists": True,
                    "file_size_bytes": path.stat().st_size,
                    "modified_time": file_modified_time(path),
                    "image_width_px": width,
                    "image_height_px": height,
                    "notes": note,
                }
            )
    return pd.DataFrame(rows)


def supplemental_manifest() -> pd.DataFrame:
    rows = []
    for experiment in SUPPLEMENTAL_EXPERIMENTS:
        experiment_path = ROOT / experiment["experiment_path"]
        table_paths = (
            sorted(experiment_path.rglob("*.csv")) if experiment_path.exists() else []
        )
        figure_paths = (
            sorted(
                [
                    path
                    for path in experiment_path.rglob("*")
                    if path.is_file()
                    and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".pdf"}
                ]
            )
            if experiment_path.exists()
            else []
        )
        notebook_paths = [
            path for path in experiment["notebook_paths"] if (ROOT / path).exists()
        ]
        missing_notebooks = [
            path for path in experiment["notebook_paths"] if not (ROOT / path).exists()
        ]
        notes = experiment["notes"]
        if not experiment_path.exists():
            notes += " Experiment directory missing."
        if missing_notebooks:
            notes += " Missing notebooks: " + list_join(missing_notebooks)

        rows.append(
            {
                "experiment_name": experiment["experiment_name"],
                "experiment_path": experiment["experiment_path"],
                "table_count": len(table_paths),
                "figure_count": len(figure_paths),
                "notebook_paths": list_join(notebook_paths),
                "key_tables": list_join([rel(path) for path in table_paths[:12]]),
                "key_figures": list_join([rel(path) for path in figure_paths[:12]]),
                "notes": notes,
            }
        )

    return pd.DataFrame(rows)


def bool_sum(frame: pd.DataFrame, column: str) -> float:
    if column not in frame.columns:
        return np.nan
    return int(frame[column].fillna(False).astype(bool).sum())


def status_ok_sum(frame: pd.DataFrame) -> float:
    if "trial_status" not in frame.columns:
        return np.nan
    return int((frame["trial_status"].fillna("").astype(str) == "ok").sum())


def reached_count(path: str) -> float:
    frame, _ = read_csv_safely(ROOT / path)
    if frame is None:
        return np.nan
    if "threshold_status" not in frame.columns:
        return np.nan
    return int((frame["threshold_status"].fillna("").astype(str) == "reached").sum())


def add_metric(
    rows: list[dict[str, Any]],
    area: str,
    metric: str,
    value: Any,
    source_path: str,
    notes: str = "",
) -> None:
    rows.append(
        {
            "area": area,
            "metric": metric,
            "value": value,
            "source_path": source_path,
            "notes": notes,
        }
    )


def key_metric_summary() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    module4_path = "outputs/tables/module4_single_target_summary.csv"
    module4, _ = read_csv_safely(ROOT / module4_path)
    if module4 is not None and not module4.empty:
        row = module4.iloc[0]
        for metric in [
            "n_observations",
            "n_wide_observations",
            "n_red_observations",
            "max_gap_days",
        ]:
            add_metric(
                rows,
                "Module 4",
                f"sanity_target_{metric}",
                row.get(metric, np.nan),
                module4_path,
            )
    else:
        add_metric(rows, "Module 4", "sanity_target_n_observations", np.nan, module4_path, "Table missing or unreadable.")

    module9_trials_path = "outputs/tables/module9_single_target_injection_recovery_trials.csv"
    module9_trials, _ = read_csv_safely(ROOT / module9_trials_path)
    if module9_trials is not None:
        n_trials = len(module9_trials)
        n_ok = status_ok_sum(module9_trials)
        n_recovered = bool_sum(module9_trials, "period_recovered_within_tolerance")
        add_metric(rows, "Module 9", "total_trials", n_trials, module9_trials_path)
        add_metric(rows, "Module 9", "ok_trials", n_ok, module9_trials_path)
        add_metric(rows, "Module 9", "n_period_recovered", n_recovered, module9_trials_path)
        add_metric(
            rows,
            "Module 9",
            "overall_recovery_fraction",
            n_recovered / n_trials if n_trials else np.nan,
            module9_trials_path,
        )
    add_metric(
        rows,
        "Module 9",
        "depth50_reached_count",
        reached_count("outputs/tables/module9_single_target_depth50_thresholds.csv"),
        "outputs/tables/module9_single_target_depth50_thresholds.csv",
    )
    add_metric(
        rows,
        "Module 9",
        "depth90_reached_count",
        reached_count("outputs/tables/module9_single_target_depth90_thresholds.csv"),
        "outputs/tables/module9_single_target_depth90_thresholds.csv",
    )

    module10_grid_path = "outputs/tables/module10_sky_position_grid.csv"
    module10_rep_path = "outputs/tables/module10_representative_positions.csv"
    module10_window_path = "outputs/tables/module10_sky_position_window_summary.csv"
    module10_grid, _ = read_csv_safely(ROOT / module10_grid_path)
    module10_rep, _ = read_csv_safely(ROOT / module10_rep_path)
    module10_window, _ = read_csv_safely(ROOT / module10_window_path)
    add_metric(
        rows,
        "Module 10",
        "n_sky_positions",
        len(module10_grid) if module10_grid is not None else np.nan,
        module10_grid_path,
    )
    add_metric(
        rows,
        "Module 10",
        "n_representative_positions",
        len(module10_rep) if module10_rep is not None else np.nan,
        module10_rep_path,
    )
    if module10_window is not None:
        for column in ["n_observations", "max_gap_days", "wide_fraction"]:
            for stat_name, value in {
                "min": module10_window[column].min(),
                "median": module10_window[column].median(),
                "max": module10_window[column].max(),
            }.items():
                add_metric(
                    rows,
                    "Module 10",
                    f"{column}_{stat_name}",
                    value,
                    module10_window_path,
                )

    module11_trials_path = "outputs/tables/module11_representative_position_recovery_trials.csv"
    module11_trials, _ = read_csv_safely(ROOT / module11_trials_path)
    if module11_trials is not None:
        n_trials = len(module11_trials)
        status_ok = module11_trials["trial_status"].fillna("").astype(str) == "ok"
        recovered = (
            module11_trials["period_recovered_within_tolerance"]
            .fillna(False)
            .astype(bool)
        )
        n_recovered = int((status_ok & recovered).sum())
        position_recovery = (
            module11_trials.loc[status_ok & recovered]
            .groupby("sky_position_id")
            .size()
        )
        add_metric(rows, "Module 11", "n_trials", n_trials, module11_trials_path)
        add_metric(rows, "Module 11", "ok_trials", int(status_ok.sum()), module11_trials_path)
        add_metric(rows, "Module 11", "n_period_recovered", n_recovered, module11_trials_path)
        add_metric(
            rows,
            "Module 11",
            "overall_recovery_fraction",
            n_recovered / n_trials if n_trials else np.nan,
            module11_trials_path,
        )
        add_metric(
            rows,
            "Module 11",
            "positions_with_nonzero_recovery",
            int(len(position_recovery)),
            module11_trials_path,
        )
    add_metric(
        rows,
        "Module 11",
        "depth50_reached_count",
        reached_count("outputs/tables/module11_representative_position_depth50_thresholds.csv"),
        "outputs/tables/module11_representative_position_depth50_thresholds.csv",
    )
    add_metric(
        rows,
        "Module 11",
        "depth90_reached_count",
        reached_count("outputs/tables/module11_representative_position_depth90_thresholds.csv"),
        "outputs/tables/module11_representative_position_depth90_thresholds.csv",
    )

    module12_null_path = "outputs/tables/module12_null_bls_trials.csv"
    module12_flags_path = (
        "outputs/tables/module12_representative_position_recovery_with_null_flags.csv"
    )
    module12_null, _ = read_csv_safely(ROOT / module12_null_path)
    module12_flags, _ = read_csv_safely(ROOT / module12_flags_path)
    if module12_null is not None:
        add_metric(rows, "Module 12", "n_null_trials", len(module12_null), module12_null_path)
        add_metric(
            rows,
            "Module 12",
            "n_successful_null_trials",
            status_ok_sum(module12_null),
            module12_null_path,
        )
    if module12_flags is not None:
        n_rows = len(module12_flags)
        n_detected = bool_sum(module12_flags, "detected_with_null_threshold")
        add_metric(
            rows,
            "Module 12",
            "n_period_recovered_from_module11",
            bool_sum(module12_flags, "period_recovered_within_tolerance"),
            module12_flags_path,
        )
        add_metric(
            rows,
            "Module 12",
            "n_passing_null_sde",
            bool_sum(module12_flags, "passes_null_sde_threshold"),
            module12_flags_path,
        )
        add_metric(
            rows,
            "Module 12",
            "n_passing_null_depth_snr",
            bool_sum(module12_flags, "passes_null_depth_snr_threshold"),
            module12_flags_path,
        )
        add_metric(
            rows,
            "Module 12",
            "n_detected_with_null_threshold",
            n_detected,
            module12_flags_path,
        )
        add_metric(
            rows,
            "Module 12",
            "overall_detection_fraction_with_null_threshold",
            n_detected / n_rows if n_rows else np.nan,
            module12_flags_path,
        )

    module5b_metrics_path = (
        "outputs/experiments/module5_monte_carlo_duration_comparison/tables/"
        "module5b_summary_metrics.csv"
    )
    module5b, _ = read_csv_safely(ROOT / module5b_metrics_path)
    if module5b is not None and not module5b.empty:
        row = module5b.iloc[0]
        for metric in ["duration_hours_values", "n_periods", "n_random_phases"]:
            add_metric(rows, "Supplemental Module 5b", metric, row.get(metric, np.nan), module5b_metrics_path)

    bright_metrics_path = (
        "outputs/experiments/bright_g_depth10_duration_sweep/tables/"
        "experiment_summary_metrics.csv"
    )
    bright_metrics, _ = read_csv_safely(ROOT / bright_metrics_path)
    if bright_metrics is not None and not bright_metrics.empty:
        row = bright_metrics.iloc[0]
        add_metric(rows, "Supplemental Module 11b", "n_trials", row.get("module11_n_trials", np.nan), bright_metrics_path)
        add_metric(
            rows,
            "Supplemental Module 11b",
            "overall_period_recovery_fraction",
            row.get("module11_overall_recovery_fraction", np.nan),
            bright_metrics_path,
        )
        add_metric(rows, "Supplemental Module 12b", "n_null_trials", row.get("module12_n_null_trials", np.nan), bright_metrics_path)
        add_metric(
            rows,
            "Supplemental Module 12b",
            "n_detected_with_null_threshold",
            row.get("module12_n_detected_with_null_threshold", np.nan),
            bright_metrics_path,
        )

    module11c_metrics_path = (
        "outputs/experiments/g_magnitude_only_sweep/tables/"
        "module11c_g_magnitude_only_summary_metrics.csv"
    )
    module11c_by_g_path = (
        "outputs/experiments/g_magnitude_only_sweep/tables/"
        "module11c_g_magnitude_only_summary_by_g.csv"
    )
    module11c_metrics, _ = read_csv_safely(ROOT / module11c_metrics_path)
    module11c_by_g, _ = read_csv_safely(ROOT / module11c_by_g_path)
    if module11c_by_g is not None:
        add_metric(
            rows,
            "Supplemental Module 11c",
            "G_values_tested",
            list_join([f"{value:g}" for value in sorted(module11c_by_g["gaia_g_mag"].unique())]),
            module11c_by_g_path,
        )
    if module11c_metrics is not None and not module11c_metrics.empty:
        row = module11c_metrics.iloc[0]
        add_metric(rows, "Supplemental Module 11c", "n_trials", row.get("n_trials", np.nan), module11c_metrics_path)
        add_metric(
            rows,
            "Supplemental Module 11c",
            "overall_recovery_fraction",
            row.get("overall_period_recovery_fraction", np.nan),
            module11c_metrics_path,
        )

    return pd.DataFrame(rows)


def markdown_table(frame: pd.DataFrame, columns: list[str] | None = None) -> str:
    if columns is not None:
        frame = frame.loc[:, columns].copy()
    if frame.empty:
        return "_No rows._"
    labels = [str(column) for column in frame.columns]
    lines = [
        "| " + " | ".join(labels) + " |",
        "| " + " | ".join(["---"] * len(labels)) + " |",
    ]
    for _, row in frame.iterrows():
        values = []
        for column in frame.columns:
            value = row[column]
            if pd.isna(value):
                text = ""
            else:
                text = str(value)
            text = text.replace("\n", " ").replace("|", "\\|")
            values.append(text)
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def metric_value(metrics: pd.DataFrame, area: str, metric: str) -> Any:
    match = metrics[(metrics["area"] == area) & (metrics["metric"] == metric)]
    if match.empty:
        return "NaN"
    return match.iloc[0]["value"]


def write_docs(
    status: pd.DataFrame,
    table_manifest: pd.DataFrame,
    figure_manifest: pd.DataFrame,
    supplemental: pd.DataFrame,
    metrics: pd.DataFrame,
    missing_structure: list[str],
    missing_selected: list[str],
) -> dict[str, Path]:
    status_table = markdown_table(
        status,
        ["module_number", "module_name", "status", "notes"],
    )
    metric_table = markdown_table(metrics, ["area", "metric", "value", "notes"])
    supplemental_table = markdown_table(
        supplemental,
        ["experiment_name", "table_count", "figure_count", "notebook_paths", "notes"],
    )

    docs: dict[str, Path] = {}

    pipeline_status = DOCS_DIR / "current_pipeline_status_modules_01_12.md"
    pipeline_status.write_text(
        "# PhotSat Detectability Pipeline Status Through Module 12\n\n"
        "## Executive Summary\n\n"
        "Modules 1-12 are completed as a baseline workflow. The pipeline currently "
        "remains synthetic and representative-position based. It is not a real "
        "catalogue analysis yet, and it is not an all-sky final detectability "
        "estimate. The empirical q95/q99 null thresholds are first-pass workflow "
        "thresholds, not final false-alarm-probability calibration.\n\n"
        "## Baseline Pipeline Diagram\n\n"
        "1. Coordinate geometry and pointing I/O\n"
        "2. PhotSatFOV observation windows\n"
        "3. Single-target event timing, noise, injection, and BLS recovery\n"
        "4. Controlled injection-recovery grids\n"
        "5. Sky-position sampling and representative-position recovery\n"
        "6. No-signal BLS null thresholds and stricter diagnostic detection flags\n\n"
        "## Module-by-Module Status Table\n\n"
        f"{status_table}\n\n"
        "## Core Outputs Generated\n\n"
        f"- Baseline tables inventoried: {len(table_manifest)}\n"
        f"- Baseline figures inventoried: {len(figure_manifest)}\n"
        f"- Supplemental experiments found: {int((supplemental['table_count'] > 0).sum())}\n\n"
        "## Key Numerical Results\n\n"
        f"{metric_table}\n\n"
        "## Main Scientific Interpretation\n\n"
        "The current outputs show that PhotSat sampling geometry and observation "
        "window structure strongly affect event catch and period recovery. Module "
        "10 identifies representative sky positions with different coverage "
        "patterns. Module 11 shows period recovery over those representative "
        "positions for synthetic injected events. Module 12 applies stricter "
        "no-signal BLS metric thresholds as a workflow diagnostic.\n\n"
        "## What These Results Do NOT Mean\n\n"
        "- They are not real catalogue-level target detections.\n"
        "- They are not an all-sky final detectability or completeness estimate.\n"
        "- They do not include final false-alarm-probability calibration.\n"
        "- Representative-position results should not be described as all-sky results.\n\n"
        "## Supplemental Experiments\n\n"
        f"{supplemental_table}\n\n"
        "## Current Limitations\n\n"
        "- The workflow uses synthetic injections and representative positions.\n"
        "- Catalogue schemas have not yet been inspected or mapped.\n"
        "- Empirical null thresholds are limited first-pass diagnostics.\n"
        "- Sky-position sampling is diagnostic rather than a final full-sky completeness model.\n\n"
        "## Recommended Next Step: Catalogue Schema Inspection\n\n"
        "Module 13 should start with catalogue schema inspection, sample rows, and "
        "column mapping. It should not begin with final target detection. The next "
        "step is to inspect available exoplanet and eclipsing-binary catalogue "
        "files, document columns, map fields onto the synthetic-injection inputs, "
        "and only then design catalogue-level evaluation.\n\n"
        "## Missing Project Structure Items\n\n"
        + ("\n".join(f"- {path}" for path in missing_structure) if missing_structure else "None.")
        + "\n\n"
        "## Missing Selected Figures\n\n"
        + ("\n".join(f"- {path}" for path in missing_selected) if missing_selected else "None.")
        + "\n",
        encoding="utf-8",
    )
    docs["pipeline_status"] = pipeline_status

    inventory = DOCS_DIR / "modules_01_12_output_inventory.md"
    inventory_lines = [
        "# Modules 01-12 Output Inventory",
        "",
        "This document inventories source files, tests, notebooks, tables, and figures "
        "for the completed baseline workflow through Module 12.",
        "",
    ]
    for module in MODULES:
        number = module["module_number"]
        inventory_lines.extend(
            [
                f"## Module {number}: {module['module_name']}",
                "",
                f"Role: {module['role']}",
                "",
                "Source files: "
                + (", ".join(module["source_files"]) if module["source_files"] else "Not applicable."),
                "",
                "Tests: "
                + (", ".join(module["test_files"]) if module["test_files"] else "Not applicable."),
                "",
                "Notebooks: "
                + (", ".join(module["notebook_files"]) if module["notebook_files"] else "Not applicable."),
                "",
            ]
        )
        module_tables = table_manifest[table_manifest["module"] == number]
        if module_tables.empty:
            inventory_lines.append("Tables: none inventoried.")
        else:
            inventory_lines.append(
                markdown_table(
                    module_tables,
                    ["filename", "n_rows", "n_columns", "notes"],
                )
            )
        inventory_lines.append("")
        module_figures = figure_manifest[figure_manifest["module"] == number]
        if module_figures.empty:
            inventory_lines.append("Figures: none inventoried.")
        else:
            inventory_lines.append(
                markdown_table(
                    module_figures,
                    ["filename", "image_width_px", "image_height_px", "notes"],
                )
            )
        inventory_lines.append("")
        status_row = status[status["module_number"] == number].iloc[0]
        if status_row["status"] != "complete":
            inventory_lines.append(f"Missing or partial outputs: {status_row['notes']}")
        else:
            inventory_lines.append("Missing or partial outputs: none.")
        inventory_lines.append("")
    inventory.write_text("\n".join(inventory_lines), encoding="utf-8")
    docs["inventory"] = inventory

    professor = DOCS_DIR / "key_results_for_professor.md"
    professor.write_text(
        "# PhotSat Detectability: Key Results for Discussion\n\n"
        "## What Has Been Implemented\n\n"
        "The project now has a completed baseline workflow through Module 12. It "
        "covers coordinate geometry, pointing I/O, PhotSatFOV observation windows, "
        "periodic-event timing, a band-aware noise model, synthetic light-curve "
        "injection, BLS recovery, controlled injection-recovery grids, sky-position "
        "sampling, representative-position recovery, and first-pass no-signal BLS "
        "null-threshold diagnostics.\n\n"
        "## Most Important Baseline Results\n\n"
        f"- Module 4 sanity target observations: {metric_value(metrics, 'Module 4', 'sanity_target_n_observations')}\n"
        f"- Module 10 sky positions sampled: {metric_value(metrics, 'Module 10', 'n_sky_positions')}\n"
        f"- Module 10 representative positions selected: {metric_value(metrics, 'Module 10', 'n_representative_positions')}\n"
        f"- Module 11 period-recovery fraction: {metric_value(metrics, 'Module 11', 'overall_recovery_fraction')}\n"
        f"- Module 12 null-threshold detection fraction: {metric_value(metrics, 'Module 12', 'overall_detection_fraction_with_null_threshold')}\n\n"
        "## What Supplemental Tests Showed\n\n"
        "The Module 5b Monte Carlo timing diagnostic smooths event catch curves by "
        "averaging over random event phases and compares 1 h, 6 h, and 12 h event "
        "durations. The bright/deep/duration sweep probes sensitivity to brighter "
        "targets, deeper events, and longer durations. The G-only sweep isolates "
        "representative-position period recovery as a function of Gaia G magnitude "
        "under one fixed high-signal event configuration.\n\n"
        "## Why The Results Are Still Preliminary\n\n"
        "The workflow is still synthetic and representative-position based. It has "
        "not inspected a real catalogue schema, mapped catalogue columns, or run "
        "catalogue-level target evaluation. Empirical q95/q99 null thresholds are "
        "workflow diagnostics, not final FAP calibration.\n\n"
        "## Proposed Next Stage\n\n"
        "Start Module 13 with catalogue schema inspection: load sample rows, document "
        "columns, map catalogue fields onto period/depth/duration/magnitude inputs, "
        "and identify missing or ambiguous fields before any final target-level "
        "detectability claims are made.\n",
        encoding="utf-8",
    )
    docs["professor"] = professor

    short = REPORT_DIR / "project_summary_short.md"
    short.write_text(
        "# PhotSat Project Summary Through Module 12\n\n"
        "Modules 1-12 are complete as a baseline synthetic and representative-position "
        "workflow. The project has generated baseline tables and figures for "
        "single-target timing/noise/recovery, sky-position sampling, representative "
        "position injection recovery, and first-pass no-signal BLS null thresholds.\n\n"
        f"- Baseline tables inventoried: {len(table_manifest)}\n"
        f"- Baseline figures inventoried: {len(figure_manifest)}\n"
        f"- Supplemental experiments found: {int((supplemental['table_count'] > 0).sum())}\n"
        f"- Module 11 recovery fraction: {metric_value(metrics, 'Module 11', 'overall_recovery_fraction')}\n"
        f"- Module 12 null-threshold detection fraction: {metric_value(metrics, 'Module 12', 'overall_detection_fraction_with_null_threshold')}\n\n"
        "These outputs are not a real catalogue analysis, not an all-sky final "
        "detectability estimate, and not final FAP calibration. The recommended "
        "next step is Module 13 catalogue schema inspection and column mapping.\n",
        encoding="utf-8",
    )
    docs["short"] = short

    return docs


def copy_selected_figures() -> tuple[list[str], list[str]]:
    copied: list[str] = []
    missing: list[str] = []
    for figure in SELECTED_FIGURES:
        source = ROOT / figure
        if not source.exists():
            missing.append(figure)
            continue
        destination_name = figure.replace("/", "__").replace("\\", "__")
        destination = SELECTED_FIGURE_DIR / destination_name
        shutil.copy2(source, destination)
        copied.append(rel(destination))
    return copied, missing


def project_structure_missing() -> list[str]:
    return [path for path in PROJECT_STRUCTURE_PATHS if not (ROOT / path).exists()]


def save_reports() -> dict[str, Any]:
    ensure_dirs()

    missing_structure = project_structure_missing()
    status = module_status_report()
    table_manifest = baseline_table_manifest()
    figure_manifest = baseline_figure_manifest()
    supplemental = supplemental_manifest()
    metrics = key_metric_summary()
    copied_figures, missing_selected = copy_selected_figures()

    csv_paths = {
        "modules_01_12_status": REPORT_DIR / "modules_01_12_status.csv",
        "baseline_table_manifest": REPORT_DIR / "baseline_table_manifest.csv",
        "baseline_figure_manifest": REPORT_DIR / "baseline_figure_manifest.csv",
        "supplemental_experiment_manifest": REPORT_DIR
        / "supplemental_experiment_manifest.csv",
        "key_metric_summary": REPORT_DIR / "key_metric_summary.csv",
    }

    status.to_csv(csv_paths["modules_01_12_status"], index=False)
    table_manifest.to_csv(csv_paths["baseline_table_manifest"], index=False)
    figure_manifest.to_csv(csv_paths["baseline_figure_manifest"], index=False)
    supplemental.to_csv(csv_paths["supplemental_experiment_manifest"], index=False)
    metrics.to_csv(csv_paths["key_metric_summary"], index=False)

    doc_paths = write_docs(
        status=status,
        table_manifest=table_manifest,
        figure_manifest=figure_manifest,
        supplemental=supplemental,
        metrics=metrics,
        missing_structure=missing_structure,
        missing_selected=missing_selected,
    )

    result = {
        "csv_paths": {key: rel(path) for key, path in csv_paths.items()},
        "doc_paths": {key: rel(path) for key, path in doc_paths.items()},
        "n_module_tables": int(len(table_manifest)),
        "n_module_figures": int(len(figure_manifest)),
        "n_supplemental_experiments_found": int((supplemental["table_count"] > 0).sum()),
        "missing_structure": missing_structure,
        "missing_selected_figures": missing_selected,
        "copied_selected_figures": copied_figures,
        "csv_read_errors": CSV_READ_ERRORS,
        "status_counts": status["status"].value_counts().to_dict(),
    }
    summary_json = REPORT_DIR / "project_summary_report_run.json"
    summary_json.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    result["summary_json"] = rel(summary_json)
    return result


def main() -> None:
    result = save_reports()
    print("Generated CSV reports:")
    for path in result["csv_paths"].values():
        print(f"- {path}")
    print("\nGenerated Markdown reports:")
    for path in result["doc_paths"].values():
        print(f"- {path}")
    print(f"\nModule tables found: {result['n_module_tables']}")
    print(f"Module figures found: {result['n_module_figures']}")
    print(f"Supplemental experiments found: {result['n_supplemental_experiments_found']}")
    print(f"Selected figures copied: {len(result['copied_selected_figures'])}")

    if result["missing_structure"]:
        print("\nMissing project structure paths:")
        for path in result["missing_structure"]:
            print(f"- {path}")
    else:
        print("\nMissing project structure paths: none")

    if result["missing_selected_figures"]:
        print("\nMissing selected figures:")
        for path in result["missing_selected_figures"]:
            print(f"- {path}")
    else:
        print("\nMissing selected figures: none")

    if result["csv_read_errors"]:
        print("\nCSV read errors:")
        for error in result["csv_read_errors"]:
            print(f"- {error}")
    else:
        print("\nCSV read errors: none")


if __name__ == "__main__":
    main()
