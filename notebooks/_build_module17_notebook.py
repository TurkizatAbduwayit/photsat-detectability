from pathlib import Path
import textwrap

import nbformat as nbf


NOTEBOOK_PATH = Path("notebooks/15_module17_nasa_priority_target_null_thresholds.ipynb")


def md(text: str):
    return nbf.v4.new_markdown_cell(textwrap.dedent(text).strip())


def code(text: str):
    return nbf.v4.new_code_cell(textwrap.dedent(text).strip() + "\n")


nb = nbf.v4.new_notebook()
nb["cells"] = [
    md(
        """
        This notebook implements Module 17: target-specific null BLS threshold diagnostics for the Module 16 NASA S/N-priority target recovery experiment. It runs no-signal BLS trials for the same selected targets, estimates empirical q95/q99 null thresholds for BLS SDE and depth-SNR, and applies those thresholds to Module 16 recovery trials. It does not produce final detections or final false-alarm probabilities.
        """
    ),
    md(
        """
        # Module 17 - Target-Specific Null BLS Thresholds

        Module 17 follows the limited Module 16 BLS recovery diagnostic. It estimates target-specific no-signal BLS peak distributions for the same selected NASA targets and applies q95/q99 empirical thresholds to Module 16 recovery rows.

        These outputs are null-threshold diagnostics for selected targets only. They are not full catalogue FAP calibration, not all-sky completeness, and not final target claims.
        """
    ),
    code(
        """
        from pathlib import Path
        import json
        import re
        import sys
        import textwrap
        from datetime import datetime, timezone

        import matplotlib.pyplot as plt
        import numpy as np
        import pandas as pd


        def find_project_root(start: Path) -> Path:
            start = start.resolve()
            for candidate in [start, *start.parents]:
                if (candidate / "src" / "photsat").exists() and (candidate / "outputs" / "tables" / "module16").exists():
                    return candidate
            raise RuntimeError("Could not find PhotSat project root.")


        PROJECT_ROOT = find_project_root(Path.cwd())
        SRC_PATH = PROJECT_ROOT / "src"
        if str(SRC_PATH) not in sys.path:
            sys.path.insert(0, str(SRC_PATH))

        from photsat.fov import PhotSatFOV
        from photsat.io import read_pointing_zip
        from photsat.target_recovery import compute_windows_for_recovery_targets
        from photsat.target_null_thresholds import (
            FORBIDDEN_DETECTION_COLUMNS,
            apply_target_null_thresholds_to_recovery,
            build_target_null_trial_grid,
            make_module17_summary_metrics,
            run_target_null_bls_grid,
            select_threshold_case_studies,
            summarize_target_null_thresholds,
            summarize_thresholded_recovery_by_seed,
            summarize_thresholded_recovery_by_snr_bin,
            summarize_thresholded_recovery_by_target,
            validate_null_threshold_targets,
        )

        print("Module 17 - NASA priority target null BLS thresholds")
        print(f"Project root: {PROJECT_ROOT}")
        """
    ),
    code(
        """
        MODULE_NAME = "Module 17 - NASA priority-target null BLS thresholds"
        TARGET_SELECTION_TABLE = PROJECT_ROOT / "outputs" / "tables" / "module16" / "module16_nasa_priority_targets_used.csv"
        MODULE16_RECOVERY_TRIALS_TABLE = PROJECT_ROOT / "outputs" / "tables" / "module16" / "module16_nasa_target_recovery_trials.csv"

        TIME_ZERO = pd.Timestamp("2028-01-01 00:00:00")
        COLOR_BIN_DEFAULT = "solar"
        NULL_RANDOM_SEEDS = list(range(1001, 1051))
        QUANTILE_LEVELS = [0.50, 0.90, 0.95, 0.99]
        PRIMARY_SDE_QUANTILE = 0.99
        PRIMARY_DEPTH_SNR_QUANTILE = 0.99
        ALSO_SAVE_Q95_FLAGS = True

        BLS_PERIOD_MIN_DAYS = 1.0
        BLS_PERIOD_MAX_DAYS = 90.0
        BLS_N_PERIODS = 5000
        BLS_PERIOD_GRID_SPACING = "linear"
        BLS_DURATION_GRID_DAYS = [
            0.02,
            0.04,
            0.06,
            0.08,
            0.10,
            0.125,
            0.15,
            0.20,
            0.25,
            0.30,
            0.40,
            0.50,
        ]
        BLS_OBJECTIVE = "snr"
        BLS_METHOD = "fast"
        BLS_OVERSAMPLE = 10
        PERIOD_TOLERANCE_FRACTION = 0.02
        PRIMARY_ALLOWED_ALIAS_FACTORS = (1.0,)
        DIAGNOSTIC_ALIAS_FACTORS = (0.5, 1.0, 2.0)
        NULL_TRIAL_MIN_IN_EVENT_POINTS = None

        SAVE_CASE_STUDY_NULL_COMPARISON_PLOTS = True
        N_CASE_STUDY_PASSING_Q99 = 3
        N_CASE_STUDY_PERIOD_RECOVERED_FAILING_Q99 = 3

        MODULE16_TABLE_DIR = PROJECT_ROOT / "outputs" / "tables" / "module16"
        MODULE15_TABLE_DIR = PROJECT_ROOT / "outputs" / "tables" / "module15"
        MODULE14_TABLE_DIR = PROJECT_ROOT / "outputs" / "tables" / "module14"
        MODULE16_SUMMARY_METRICS_TABLE = MODULE16_TABLE_DIR / "module16_nasa_summary_metrics.csv"
        MODULE16_TARGET_SUMMARY_TABLE = MODULE16_TABLE_DIR / "module16_nasa_target_recovery_summary_by_target.csv"
        MODULE15_TOP25_TABLE = MODULE15_TABLE_DIR / "module15_nasa_snr_screening_priority_top25.csv"
        MODULE14_TARGET_SUMMARY_TABLE = MODULE14_TABLE_DIR / "module14_nasa_target_sampling_summary.csv"
        POINTING_ZIP = PROJECT_ROOT / "data" / "raw" / "pointing" / "2028.zip"

        TABLE_DIR = PROJECT_ROOT / "outputs" / "tables" / "module17"
        FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures" / "module17"
        REPORT_DIR = PROJECT_ROOT / "outputs" / "reports" / "module17"
        DOCS_DIR = PROJECT_ROOT / "docs"
        for path in [TABLE_DIR, FIGURE_DIR, REPORT_DIR, DOCS_DIR]:
            path.mkdir(parents=True, exist_ok=True)

        required_module16 = [
            TARGET_SELECTION_TABLE,
            MODULE16_RECOVERY_TRIALS_TABLE,
            MODULE16_TABLE_DIR / "module16_nasa_target_recovery_trial_grid.csv",
            MODULE16_TARGET_SUMMARY_TABLE,
            MODULE16_SUMMARY_METRICS_TABLE,
        ]
        missing_module16 = [path for path in required_module16 if not path.exists()]
        if missing_module16:
            raise FileNotFoundError("Module 16 recovery outputs not found. Run Module 16 before Module 17.")
        if not POINTING_ZIP.exists():
            raise FileNotFoundError(f"Pointing file not found: {POINTING_ZIP}")

        config = {
            "module_name": MODULE_NAME,
            "target_selection_table": str(TARGET_SELECTION_TABLE.relative_to(PROJECT_ROOT)),
            "module16_recovery_trials_table": str(MODULE16_RECOVERY_TRIALS_TABLE.relative_to(PROJECT_ROOT)),
            "time_zero": str(TIME_ZERO),
            "color_bin_default": COLOR_BIN_DEFAULT,
            "null_random_seeds": NULL_RANDOM_SEEDS,
            "quantile_levels": QUANTILE_LEVELS,
            "primary_sde_quantile": PRIMARY_SDE_QUANTILE,
            "primary_depth_snr_quantile": PRIMARY_DEPTH_SNR_QUANTILE,
            "also_save_q95_flags": ALSO_SAVE_Q95_FLAGS,
            "bls_period_min_days": BLS_PERIOD_MIN_DAYS,
            "bls_period_max_days": BLS_PERIOD_MAX_DAYS,
            "bls_n_periods": BLS_N_PERIODS,
            "bls_period_grid_spacing": BLS_PERIOD_GRID_SPACING,
            "bls_duration_grid_days": BLS_DURATION_GRID_DAYS,
            "bls_objective": BLS_OBJECTIVE,
            "bls_method": BLS_METHOD,
            "bls_oversample": BLS_OVERSAMPLE,
            "period_tolerance_fraction": PERIOD_TOLERANCE_FRACTION,
            "primary_allowed_alias_factors": list(PRIMARY_ALLOWED_ALIAS_FACTORS),
            "diagnostic_alias_factors": list(DIAGNOSTIC_ALIAS_FACTORS),
            "null_trial_min_in_event_points": NULL_TRIAL_MIN_IN_EVENT_POINTS,
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }
        config_path = REPORT_DIR / "module17_nasa_priority_target_null_thresholds_config.json"
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
        print(f"Saved config: {config_path}")
        """
    ),
    code(
        """
        selected_raw = pd.read_csv(TARGET_SELECTION_TABLE)
        module16_recovery = pd.read_csv(MODULE16_RECOVERY_TRIALS_TABLE)
        module16_metrics = pd.read_csv(MODULE16_SUMMARY_METRICS_TABLE)

        selected_targets = validate_null_threshold_targets(selected_raw)
        if len(selected_targets) == 0:
            raise AssertionError("Selected target count must be > 0.")

        null_targets_path = TABLE_DIR / "module17_nasa_null_targets_used.csv"
        selected_targets.to_csv(null_targets_path, index=False)

        forbidden_recovery_cols = FORBIDDEN_DETECTION_COLUMNS & set(module16_recovery.columns)
        if forbidden_recovery_cols:
            raise AssertionError(f"Forbidden columns present in Module 16 recovery table: {sorted(forbidden_recovery_cols)}")

        print(f"Selected targets: {len(selected_targets)}")
        print(f"Module 16 recovery rows: {len(module16_recovery)}")
        print(f"Saved null targets used: {null_targets_path}")
        """
    ),
    code(
        """
        pointing = read_pointing_zip(POINTING_ZIP)
        windows_by_position = compute_windows_for_recovery_targets(
            pointing=pointing,
            targets=selected_targets,
            fov_model=PhotSatFOV(),
        )
        print(f"Computed windows for {len(windows_by_position)} selected target positions.")

        null_trial_grid = build_target_null_trial_grid(
            selected_targets,
            null_random_seeds=NULL_RANDOM_SEEDS,
        )
        expected_null_trials = len(selected_targets) * len(NULL_RANDOM_SEEDS)
        if len(null_trial_grid) != expected_null_trials:
            raise AssertionError("Null trial grid row count must equal selected targets x null seeds.")
        if not np.allclose(pd.to_numeric(null_trial_grid["depth_flux"], errors="coerce"), 0.0):
            raise AssertionError("All null trial depth_flux values must be 0.0.")

        null_trial_grid_path = TABLE_DIR / "module17_nasa_target_null_trial_grid.csv"
        null_trial_grid.to_csv(null_trial_grid_path, index=False)
        print(f"Expected null trial count: {expected_null_trials}")
        print(f"Actual null trial count: {len(null_trial_grid)}")
        print(f"Saved null trial grid: {null_trial_grid_path}")
        """
    ),
    code(
        """
        periods = np.linspace(BLS_PERIOD_MIN_DAYS, BLS_PERIOD_MAX_DAYS, BLS_N_PERIODS)
        durations = np.asarray(BLS_DURATION_GRID_DAYS, dtype=float)
        if max(durations) >= min(periods):
            raise AssertionError("Every BLS duration must be shorter than the minimum BLS period.")

        null_results = run_target_null_bls_grid(
            null_trial_grid=null_trial_grid,
            windows_by_position=windows_by_position,
            periods=periods,
            durations=durations,
            objective=BLS_OBJECTIVE,
            method=BLS_METHOD,
            oversample=BLS_OVERSAMPLE,
            time_zero=TIME_ZERO,
            progress=True,
            progress_every=25,
        )
        if len(null_results) != len(null_trial_grid):
            raise AssertionError("Null results row count must equal null trial grid row count.")
        null_results_path = TABLE_DIR / "module17_nasa_target_null_bls_trials.csv"
        null_results.to_csv(null_results_path, index=False)
        print(f"Saved null BLS trials: {null_results_path} ({len(null_results)} rows)")
        print("Null trial status counts:")
        print(null_results["trial_status"].value_counts(dropna=False).to_string())
        """
    ),
    code(
        """
        null_thresholds = summarize_target_null_thresholds(
            null_results,
            quantile_levels=QUANTILE_LEVELS,
        )
        if len(null_thresholds) != len(selected_targets):
            print(f"Warning: threshold rows ({len(null_thresholds)}) differ from selected targets ({len(selected_targets)}).")
        for metric in ["best_power_sde", "best_depth_snr"]:
            q95 = pd.to_numeric(null_thresholds[f"{metric}_q95"], errors="coerce")
            q99 = pd.to_numeric(null_thresholds[f"{metric}_q99"], errors="coerce")
            if not (q99.dropna() >= q95.dropna()).all():
                raise AssertionError(f"{metric} q99 must be >= q95 where finite.")

        null_thresholds_path = TABLE_DIR / "module17_nasa_target_null_thresholds.csv"
        null_thresholds.to_csv(null_thresholds_path, index=False)
        print(f"Saved target null thresholds: {null_thresholds_path} ({len(null_thresholds)} rows)")
        """
    ),
    code(
        """
        thresholded_recovery = apply_target_null_thresholds_to_recovery(
            recovery_results=module16_recovery,
            null_thresholds=null_thresholds,
            sde_quantile=PRIMARY_SDE_QUANTILE,
            depth_snr_quantile=PRIMARY_DEPTH_SNR_QUANTILE,
            require_primary_period_recovery=True,
        )
        if len(thresholded_recovery) != len(module16_recovery):
            raise AssertionError("Thresholded recovery table must preserve Module 16 recovery row count.")
        if FORBIDDEN_DETECTION_COLUMNS & set(thresholded_recovery.columns):
            raise AssertionError("Forbidden final-detection columns were created.")
        missing = thresholded_recovery["missing_threshold_flag"].fillna(False).astype(bool)
        if missing.any():
            pass_cols = [
                "passes_target_null_both_q99",
                "primary_period_recovery_passes_q99_null",
                "passes_target_null_both_q95",
                "primary_period_recovery_passes_q95_null",
            ]
            if thresholded_recovery.loc[missing, pass_cols].any().any():
                raise AssertionError("Rows with missing thresholds must not pass null threshold flags.")

        thresholded_recovery_path = TABLE_DIR / "module17_nasa_module16_recovery_with_null_flags.csv"
        thresholded_recovery.to_csv(thresholded_recovery_path, index=False)
        print(f"Saved thresholded Module 16 recovery table: {thresholded_recovery_path} ({len(thresholded_recovery)} rows)")
        """
    ),
    code(
        """
        summary_by_target = summarize_thresholded_recovery_by_target(thresholded_recovery)
        summary_by_snr_bin = summarize_thresholded_recovery_by_snr_bin(thresholded_recovery)
        summary_by_seed = summarize_thresholded_recovery_by_seed(thresholded_recovery)

        primary_recovered = thresholded_recovery["period_recovered_within_tolerance"].fillna(False).astype(bool) & thresholded_recovery["trial_status"].eq("ok")
        q99_primary = thresholded_recovery["primary_period_recovery_passes_q99_null"].fillna(False).astype(bool)
        q95_primary = thresholded_recovery["primary_period_recovery_passes_q95_null"].fillna(False).astype(bool)
        alias_q99 = thresholded_recovery["alias_diagnostic_recovery_passes_q99_null"].fillna(False).astype(bool)
        high_snr_diag = (
            pd.to_numeric(thresholded_recovery["epoch_expected_event_snr"], errors="coerce") >= 5.0
        ) & ((~primary_recovered) | (~thresholded_recovery["passes_target_null_both_q99"].fillna(False).astype(bool)))

        primary_q99 = thresholded_recovery.loc[q99_primary].copy()
        primary_q95 = thresholded_recovery.loc[q95_primary].copy()
        primary_fail_q99 = thresholded_recovery.loc[primary_recovered & (~q99_primary)].copy()
        alias_q99_rows = thresholded_recovery.loc[alias_q99].copy()
        high_snr_diag_rows = thresholded_recovery.loc[high_snr_diag].copy()
        null_skipped_or_error = null_results.loc[~null_results["trial_status"].eq("ok")].copy()
        case_studies = select_threshold_case_studies(
            thresholded_recovery,
            n_passing_q99=N_CASE_STUDY_PASSING_Q99,
            n_period_recovered_failing_q99=N_CASE_STUDY_PERIOD_RECOVERED_FAILING_Q99,
        )

        summary_by_target_path = TABLE_DIR / "module17_nasa_thresholded_recovery_summary_by_target.csv"
        summary_by_snr_bin_path = TABLE_DIR / "module17_nasa_thresholded_recovery_summary_by_snr_bin.csv"
        summary_by_seed_path = TABLE_DIR / "module17_nasa_thresholded_recovery_summary_by_seed.csv"
        primary_q99_path = TABLE_DIR / "module17_nasa_primary_recovery_passing_q99_null.csv"
        primary_q95_path = TABLE_DIR / "module17_nasa_primary_recovery_passing_q95_null.csv"
        primary_fail_q99_path = TABLE_DIR / "module17_nasa_primary_recovery_failing_q99_null.csv"
        alias_q99_path = TABLE_DIR / "module17_nasa_alias_diagnostic_recovery_passing_q99_null.csv"
        high_snr_diag_path = TABLE_DIR / "module17_nasa_high_snr_nonrecovered_or_null_failing_trials.csv"
        null_skipped_error_path = TABLE_DIR / "module17_nasa_null_skipped_or_error_trials.csv"
        case_study_path = TABLE_DIR / "module17_nasa_threshold_case_study_trials.csv"

        summary_by_target.to_csv(summary_by_target_path, index=False)
        summary_by_snr_bin.to_csv(summary_by_snr_bin_path, index=False)
        summary_by_seed.to_csv(summary_by_seed_path, index=False)
        primary_q99.to_csv(primary_q99_path, index=False)
        primary_q95.to_csv(primary_q95_path, index=False)
        primary_fail_q99.to_csv(primary_fail_q99_path, index=False)
        alias_q99_rows.to_csv(alias_q99_path, index=False)
        high_snr_diag_rows.to_csv(high_snr_diag_path, index=False)
        null_skipped_or_error.to_csv(null_skipped_error_path, index=False)
        case_studies.to_csv(case_study_path, index=False)

        for path in [
            summary_by_target_path,
            summary_by_snr_bin_path,
            summary_by_seed_path,
            primary_q99_path,
            primary_q95_path,
            primary_fail_q99_path,
            alias_q99_path,
            high_snr_diag_path,
            null_skipped_error_path,
            case_study_path,
        ]:
            print(f"Saved table: {path} ({len(pd.read_csv(path))} rows)")
        """
    ),
    code(
        """
        metrics = make_module17_summary_metrics(
            null_results=null_results,
            null_thresholds=null_thresholds,
            thresholded_results=thresholded_recovery,
        )
        metrics.insert(0, "module_name", MODULE_NAME)
        metrics.insert(1, "selected_targets_table", str(TARGET_SELECTION_TABLE.relative_to(PROJECT_ROOT)))
        metrics.insert(2, "module16_recovery_trials_table", str(MODULE16_RECOVERY_TRIALS_TABLE.relative_to(PROJECT_ROOT)))
        metrics["n_null_seeds_per_target"] = len(NULL_RANDOM_SEEDS)
        metrics["quantile_levels"] = ",".join(f"{q:g}" for q in QUANTILE_LEVELS)
        metrics["primary_sde_quantile"] = PRIMARY_SDE_QUANTILE
        metrics["primary_depth_snr_quantile"] = PRIMARY_DEPTH_SNR_QUANTILE
        metrics["no_final_fap_claim"] = True

        summary_metrics_path = TABLE_DIR / "module17_nasa_summary_metrics.csv"
        metrics.to_csv(summary_metrics_path, index=False)
        print(f"Saved summary metrics: {summary_metrics_path}")
        print(metrics.to_string(index=False))
        """
    ),
    code(
        """
        def num(frame, column):
            return pd.to_numeric(frame[column], errors="coerce")


        def save_figure(path):
            plt.tight_layout()
            plt.savefig(path, dpi=200)
            plt.close()
            print(f"Saved figure: {path}")


        null_ok = null_results.loc[null_results["trial_status"].eq("ok")].copy()
        global_sde_q95 = num(null_ok, "best_power_sde").quantile(0.95)
        global_sde_q99 = num(null_ok, "best_power_sde").quantile(0.99)
        global_depth_q95 = num(null_ok, "best_depth_snr").quantile(0.95)
        global_depth_q99 = num(null_ok, "best_depth_snr").quantile(0.99)

        plt.figure(figsize=(7, 4.5))
        plt.hist(num(null_ok, "best_power_sde").dropna(), bins=35)
        plt.axvline(global_sde_q95, linestyle="--", linewidth=1, label="global q95")
        plt.axvline(global_sde_q99, linestyle=":", linewidth=1, label="global q99")
        plt.xlabel("Null best_power_sde")
        plt.ylabel("Number of null trials")
        plt.title("Null BLS SDE distribution for selected NASA targets")
        plt.legend()
        plt.grid(alpha=0.3)
        save_figure(FIGURE_DIR / "module17_null_best_power_sde_distribution.png")

        plt.figure(figsize=(7, 4.5))
        plt.hist(num(null_ok, "best_depth_snr").dropna(), bins=35)
        plt.axvline(global_depth_q95, linestyle="--", linewidth=1, label="global q95")
        plt.axvline(global_depth_q99, linestyle=":", linewidth=1, label="global q99")
        plt.xlabel("Null best_depth_snr")
        plt.ylabel("Number of null trials")
        plt.title("Null BLS depth-S/N distribution for selected NASA targets")
        plt.legend()
        plt.grid(alpha=0.3)
        save_figure(FIGURE_DIR / "module17_null_best_depth_snr_distribution.png")

        labels = null_thresholds["target_name"].astype(str)
        plt.figure(figsize=(10, 5))
        plt.bar(labels, num(null_thresholds, "best_power_sde_q99"))
        plt.xlabel("Target")
        plt.ylabel("Target-specific best_power_sde q99")
        plt.title("Target-specific null SDE q99")
        plt.xticks(rotation=75, ha="right")
        plt.grid(axis="y", alpha=0.3)
        save_figure(FIGURE_DIR / "module17_target_null_sde_q99_by_target.png")

        plt.figure(figsize=(10, 5))
        plt.bar(labels, num(null_thresholds, "best_depth_snr_q99"))
        plt.xlabel("Target")
        plt.ylabel("Target-specific best_depth_snr q99")
        plt.title("Target-specific null depth-S/N q99")
        plt.xticks(rotation=75, ha="right")
        plt.grid(axis="y", alpha=0.3)
        save_figure(FIGURE_DIR / "module17_target_null_depth_snr_q99_by_target.png")

        primary = thresholded_recovery["period_recovered_within_tolerance"].fillna(False).astype(bool)
        plt.figure(figsize=(6, 6))
        x = num(thresholded_recovery, "target_null_sde_threshold_q99")
        y = num(thresholded_recovery, "best_power_sde")
        plt.scatter(x, y, c=primary.astype(int), s=24)
        finite = pd.concat([x, y], axis=1).dropna()
        if len(finite) > 0:
            lo = float(finite.min().min())
            hi = float(finite.max().max())
            plt.plot([lo, hi], [lo, hi], linestyle="--", linewidth=1)
        plt.xlabel("Target null SDE q99 threshold")
        plt.ylabel("Module 16 best_power_sde")
        plt.title("Recovery SDE versus target q99 threshold")
        plt.grid(alpha=0.3)
        save_figure(FIGURE_DIR / "module17_recovery_sde_vs_target_q99_threshold.png")

        plt.figure(figsize=(6, 6))
        x = num(thresholded_recovery, "target_null_depth_snr_threshold_q99")
        y = num(thresholded_recovery, "best_depth_snr")
        plt.scatter(x, y, c=primary.astype(int), s=24)
        finite = pd.concat([x, y], axis=1).dropna()
        if len(finite) > 0:
            lo = float(finite.min().min())
            hi = float(finite.max().max())
            plt.plot([lo, hi], [lo, hi], linestyle="--", linewidth=1)
        plt.xlabel("Target null depth-S/N q99 threshold")
        plt.ylabel("Module 16 best_depth_snr")
        plt.title("Recovery depth-S/N versus target q99 threshold")
        plt.grid(alpha=0.3)
        save_figure(FIGURE_DIR / "module17_recovery_depth_snr_vs_target_q99_threshold.png")

        plt.figure(figsize=(6, 6))
        plt.scatter(num(summary_by_target, "primary_recovery_fraction"), num(summary_by_target, "primary_recovery_q99_null_fraction"), s=32)
        plt.plot([0, 1], [0, 1], linestyle="--", linewidth=1)
        plt.xlabel("Primary period-recovery fraction")
        plt.ylabel("q99-thresholded primary recovery fraction")
        plt.title("Primary recovery versus q99-thresholded recovery by target")
        plt.grid(alpha=0.3)
        save_figure(FIGURE_DIR / "module17_primary_recovery_vs_q99_thresholded_recovery_by_target.png")

        x = np.arange(len(summary_by_target))
        width = 0.26
        plt.figure(figsize=(11, 5))
        plt.bar(x - width, num(summary_by_target, "primary_recovery_fraction"), width=width, label="primary")
        plt.bar(x, num(summary_by_target, "primary_recovery_q95_null_fraction"), width=width, label="q95")
        plt.bar(x + width, num(summary_by_target, "primary_recovery_q99_null_fraction"), width=width, label="q99")
        plt.xticks(x, summary_by_target["target_name"].astype(str), rotation=75, ha="right")
        plt.xlabel("Target")
        plt.ylabel("Fraction of trials")
        plt.title("Recovery fractions before and after null thresholds")
        plt.legend()
        plt.grid(axis="y", alpha=0.3)
        save_figure(FIGURE_DIR / "module17_recovery_fraction_bars_by_target.png")

        x = np.arange(len(summary_by_snr_bin))
        plt.figure(figsize=(8, 4.8))
        plt.bar(x - 0.18, num(summary_by_snr_bin, "primary_recovery_fraction"), width=0.36, label="primary")
        plt.bar(x + 0.18, num(summary_by_snr_bin, "primary_q99_null_fraction"), width=0.36, label="q99")
        plt.xticks(x, summary_by_snr_bin["epoch_expected_event_snr_bin"].astype(str))
        plt.xlabel("Epoch expected event S/N bin")
        plt.ylabel("Fraction of trials")
        plt.title("Thresholded recovery by S/N bin")
        plt.legend()
        plt.grid(axis="y", alpha=0.3)
        save_figure(FIGURE_DIR / "module17_thresholded_recovery_by_snr_bin.png")

        q99_rows = thresholded_recovery.loc[thresholded_recovery["primary_period_recovery_passes_q99_null"].fillna(False).astype(bool)]
        plt.figure(figsize=(6, 6))
        if len(q99_rows) > 0:
            plt.scatter(num(q99_rows, "period_days"), num(q99_rows, "best_period_days"), s=30)
            lo = float(min(num(q99_rows, "period_days").min(), num(q99_rows, "best_period_days").min()))
            hi = float(max(num(q99_rows, "period_days").max(), num(q99_rows, "best_period_days").max()))
            plt.plot([lo, hi], [lo, hi], linestyle="--", linewidth=1)
            plt.xlabel("Catalogue period [days]")
            plt.ylabel("Best BLS period [days]")
        else:
            plt.text(0.5, 0.5, "No q99-passing primary period recoveries", ha="center", va="center", transform=plt.gca().transAxes)
            plt.xlabel("Catalogue period [days]")
            plt.ylabel("Best BLS period [days]")
        plt.title("q99-passing primary recoveries: best period versus catalogue period")
        plt.grid(alpha=0.3)
        save_figure(FIGURE_DIR / "module17_q99_passing_candidates_best_period_vs_injected_period.png")

        recovered_rows = thresholded_recovery.loc[primary].copy()
        plt.figure(figsize=(7, 4.8))
        ratio = num(recovered_rows, "best_power_sde") / num(recovered_rows, "target_null_sde_threshold_q99")
        plt.scatter(num(recovered_rows, "epoch_expected_event_snr"), ratio, s=28)
        plt.axhline(1.0, linestyle="--", linewidth=1)
        plt.xlabel("Epoch expected event S/N")
        plt.ylabel("best_power_sde / target q99 SDE threshold")
        plt.title("Period-recovered rows relative to q99 SDE threshold")
        plt.grid(alpha=0.3)
        save_figure(FIGURE_DIR / "module17_period_recovered_failing_q99_sde.png")

        plt.figure(figsize=(7, 4.8))
        plt.scatter(num(summary_by_target, "n_observations"), num(summary_by_target, "target_null_sde_threshold_q99"), s=32)
        plt.xlabel("Number of observations")
        plt.ylabel("Target null SDE q99 threshold")
        plt.title("q99 SDE threshold versus observation count")
        plt.grid(alpha=0.3)
        save_figure(FIGURE_DIR / "module17_q99_threshold_vs_n_observations.png")

        plt.figure(figsize=(7, 4.8))
        plt.scatter(num(summary_by_target, "epoch_expected_event_snr"), num(summary_by_target, "target_null_sde_threshold_q99"), s=32)
        plt.xlabel("Epoch expected event S/N")
        plt.ylabel("Target null SDE q99 threshold")
        plt.title("q99 SDE threshold versus epoch expected S/N")
        plt.grid(alpha=0.3)
        save_figure(FIGURE_DIR / "module17_q99_threshold_vs_epoch_snr.png")

        status_counts = null_results["trial_status"].value_counts()
        plt.figure(figsize=(7, 4.5))
        plt.bar(status_counts.index.astype(str), status_counts.values)
        plt.xlabel("Null trial status")
        plt.ylabel("Number of null trials")
        plt.title("Null trial status counts")
        plt.grid(axis="y", alpha=0.3)
        save_figure(FIGURE_DIR / "module17_trial_status_counts_null.png")

        flag_counts = {
            "primary recovered": int(primary.sum()),
            "passes q95 both": int(thresholded_recovery["passes_target_null_both_q95"].sum()),
            "primary + q95 both": int(q95_primary.sum()),
            "passes q99 both": int(thresholded_recovery["passes_target_null_both_q99"].sum()),
            "primary + q99 both": int(q99_primary.sum()),
        }
        plt.figure(figsize=(8, 4.8))
        plt.bar(list(flag_counts), list(flag_counts.values()))
        plt.ylabel("Number of Module 16 rows")
        plt.title("Module 16 flag counts after thresholding")
        plt.xticks(rotation=35, ha="right")
        plt.grid(axis="y", alpha=0.3)
        save_figure(FIGURE_DIR / "module17_module16_flag_counts_after_thresholding.png")

        plt.figure(figsize=(7, 4.8))
        plt.scatter(selected_targets["ra_deg"], selected_targets["dec_deg"], c="lightgrey", s=30, label="selected targets")
        q99_target_indices = set(q99_rows["target_index"].dropna().astype(int))
        q99_targets = selected_targets.loc[selected_targets["target_index"].isin(q99_target_indices)]
        if len(q99_targets) > 0:
            plt.scatter(q99_targets["ra_deg"], q99_targets["dec_deg"], s=50, label=">=1 q99-thresholded primary recovery")
        plt.xlabel("RA [deg]")
        plt.ylabel("Dec [deg]")
        plt.title("Selected targets with q99-thresholded primary recovery highlighted")
        plt.legend()
        plt.grid(alpha=0.3)
        save_figure(FIGURE_DIR / "module17_selected_targets_sky_q99_recovery.png")
        """
    ),
    code(
        """
        def safe_name(text):
            return re.sub(r"[^A-Za-z0-9]+", "_", str(text)).strip("_")[:60] or "target"


        if SAVE_CASE_STUDY_NULL_COMPARISON_PLOTS and len(case_studies) > 0:
            for _, row in case_studies.iterrows():
                reason = str(row["case_study_reason"])
                target_slug = safe_name(row["target_name"])
                fig_suffix = "pass_q99" if "passes" in reason else "fail_q99"
                plt.figure(figsize=(7, 4.8))
                plt.bar(
                    ["best SDE", "q95 SDE", "q99 SDE"],
                    [
                        row.get("best_power_sde", np.nan),
                        row.get("target_null_sde_threshold_q95", np.nan),
                        row.get("target_null_sde_threshold_q99", np.nan),
                    ],
                )
                plt.ylabel("BLS SDE")
                plt.title(f"{row['target_name']} seed {int(row['random_seed'])}: {reason}")
                plt.grid(axis="y", alpha=0.3)
                path = FIGURE_DIR / f"module17_case_study_period_recovered_{fig_suffix}_{target_slug}.png"
                plt.tight_layout()
                plt.savefig(path, dpi=200)
                plt.close()
                print(f"Saved case-study threshold figure: {path}")
        """
    ),
    code(
        """
        table_paths = [
            null_targets_path,
            null_trial_grid_path,
            null_results_path,
            null_thresholds_path,
            thresholded_recovery_path,
            summary_by_target_path,
            summary_by_snr_bin_path,
            summary_by_seed_path,
            primary_q99_path,
            primary_q95_path,
            primary_fail_q99_path,
            alias_q99_path,
            high_snr_diag_path,
            null_skipped_error_path,
            case_study_path,
            summary_metrics_path,
        ]
        figure_paths = sorted(FIGURE_DIR.glob("module17_*.png"))

        def rel(path):
            return str(Path(path).relative_to(PROJECT_ROOT)).replace("\\\\", "/")


        def row_count(path):
            try:
                return len(pd.read_csv(path))
            except Exception:
                return 0


        def dataframe_to_markdown(frame):
            columns = list(frame.columns)
            lines = ["| " + " | ".join(columns) + " |"]
            lines.append("| " + " | ".join(["---"] * len(columns)) + " |")
            for _, item in frame.iterrows():
                values = []
                for column in columns:
                    value = item[column]
                    if isinstance(value, float):
                        values.append(f"{value:.6g}")
                    else:
                        values.append(str(value))
                lines.append("| " + " | ".join(values) + " |")
            return "\\n".join(lines)


        table_lines = [f"- `{rel(path)}` - {row_count(path)} rows" for path in table_paths]
        figure_lines = [f"- `{rel(path)}`" for path in figure_paths]
        metric_row = metrics.iloc[0]
        q99_targets = summary_by_target.loc[summary_by_target["n_primary_recovery_passes_q99_null"] > 0]
        q99_target_preview = q99_targets[["target_name", "n_primary_recovery_passes_q99_null", "primary_recovery_q99_null_fraction", "epoch_expected_event_snr"]].head(10) if len(q99_targets) else pd.DataFrame(columns=["target_name", "n_primary_recovery_passes_q99_null", "primary_recovery_q99_null_fraction", "epoch_expected_event_snr"])

        docs_report_path = DOCS_DIR / "module17_nasa_priority_target_null_thresholds.md"
        report = f'''# Module 17 - Target-Specific Null BLS Thresholds for NASA Priority Targets

        ## Purpose

        Module 17 follows Module 16 limited BLS recovery. It runs no-signal BLS trials for the same selected NASA targets, estimates target-specific q95/q99 thresholds, and applies those thresholds to Module 16 recovery results. It does not produce final target claims or final FAP calibration.

        ## Inputs

        - Module 16 selected targets: `{rel(TARGET_SELECTION_TABLE)}`
        - Module 16 recovery trials: `{rel(MODULE16_RECOVERY_TRIALS_TABLE)}`
        - 2028 pointing: `{rel(POINTING_ZIP)}`
        - BLS configuration inherited from Module 16: {BLS_N_PERIODS} periods over {BLS_PERIOD_MIN_DAYS:g}-{BLS_PERIOD_MAX_DAYS:g} days, durations `{BLS_DURATION_GRID_DAYS}`.

        ## Null Trial Method

        Null trials use `depth_flux = 0.0`, the same target windows, the same Gaia G magnitude and WIDE/RED noise model, and the same BLS grid. No signal is injected, but BLS still returns a strongest candidate in pure noise.

        ## Threshold Definition

        Thresholds are target-specific q95 and q99 quantiles of null `best_power_sde` and null `best_depth_snr`. Passing q99 means stronger than most no-signal peaks in this finite null sample. It is not final FAP calibration.

        ## Applying Thresholds

        q99-thresholded period recovery requires:

        - `period_recovered_within_tolerance == True`
        - `best_power_sde >= target-specific q99 null SDE`
        - `best_depth_snr >= target-specific q99 null depth-SNR`

        ## Output Tables

        {chr(10).join(table_lines)}

        ## Output Figures

        {chr(10).join(figure_lines)}

        ## Key Results

        - Selected targets: {int(metric_row["n_selected_targets"])}
        - Null trials: {int(metric_row["n_null_trials"])}
        - Successful null trials: {int(metric_row["n_successful_null_trials"])}
        - Null skipped/error trials: {int(metric_row["n_skipped_null_trials"])} / {int(metric_row["n_error_null_trials"])}
        - Target q99 SDE range: {float(metric_row["min_target_null_sde_q99"]):.3f} - {float(metric_row["max_target_null_sde_q99"]):.3f}
        - Target q99 depth-S/N range: {float(metric_row["min_target_null_depth_snr_q99"]):.3f} - {float(metric_row["max_target_null_depth_snr_q99"]):.3f}
        - Module 16 primary period recovered rows: {int(metric_row["n_primary_period_recovered"])}
        - Primary recovery passing q95 null thresholds: {int(metric_row["n_primary_recovery_passing_q95_null"])}
        - Primary recovery passing q99 null thresholds: {int(metric_row["n_primary_recovery_passing_q99_null"])}
        - Targets with at least one q99-thresholded primary period recovery: {int(metric_row["n_targets_with_primary_q99_passing_recovery"])}

        q99-thresholded target preview:

        {dataframe_to_markdown(q99_target_preview)}

        ## Interpretation

        Some Module 16 period recoveries may not pass target-specific null thresholds. High expected S/N does not guarantee false-alarm-aware robustness. The target window function changes the strength of no-signal BLS peaks. q99-thresholded rows are candidates for further inspection, not final target claims.

        ## Limitations

        - Finite null seeds: {len(NULL_RANDOM_SEEDS)} per target.
        - q99 from {len(NULL_RANDOM_SEEDS)} seeds is coarse.
        - No final FAP calibration.
        - No real PhotSat observations.
        - Synthetic noise only.
        - No stellar variability or systematics.
        - Limited top-priority target subset.
        - Ephemeris caveats inherited from Module 14/16.
        - No all-catalogue completeness.

        ## Recommended Next Step

        Module 18 should inspect q99-passing and high-S/N failing cases with periodogram case studies, alias diagnostics, phase-folded light curves, and possible ephemeris propagation or BLS-duration-grid refinements. Alternatively, expand null seeds for more stable q99 thresholds.
        '''
        docs_report_path.write_text(textwrap.dedent(report).strip() + "\\n", encoding="utf-8")
        print(f"Saved Markdown report: {docs_report_path}")
        """
    ),
    code(
        """
        print("Module 17 summary")
        print(f"Module 16 target file used: {TARGET_SELECTION_TABLE}")
        print(f"Module 16 recovery trials file used: {MODULE16_RECOVERY_TRIALS_TABLE}")
        print(f"Selected targets: {int(metric_row['n_selected_targets'])}")
        print(f"Null seeds: {NULL_RANDOM_SEEDS[0]}..{NULL_RANDOM_SEEDS[-1]} ({len(NULL_RANDOM_SEEDS)} per target)")
        print(f"Null trials: {int(metric_row['n_null_trials'])}")
        print("Null trial status counts:")
        print(null_results["trial_status"].value_counts(dropna=False).to_string())
        print(f"Successful null trials: {int(metric_row['n_successful_null_trials'])}")
        print(f"q99 SDE min/median/max: {float(metric_row['min_target_null_sde_q99']):.3f} / {float(metric_row['median_target_null_sde_q99']):.3f} / {float(metric_row['max_target_null_sde_q99']):.3f}")
        print(f"q99 depth-SNR min/median/max: {float(metric_row['min_target_null_depth_snr_q99']):.3f} / {float(metric_row['median_target_null_depth_snr_q99']):.3f} / {float(metric_row['max_target_null_depth_snr_q99']):.3f}")
        print(f"Module 16 primary recovered rows: {int(metric_row['n_primary_period_recovered'])}")
        print(f"Primary recovered + q95 null: {int(metric_row['n_primary_recovery_passing_q95_null'])}")
        print(f"Primary recovered + q99 null: {int(metric_row['n_primary_recovery_passing_q99_null'])}")
        print(f"Targets with >=1 q99-thresholded primary period recovery: {int(metric_row['n_targets_with_primary_q99_passing_recovery'])}")
        if len(null_skipped_or_error) > 0:
            print("Null skipped/error trial sample:")
            print(null_skipped_or_error.head().to_string(index=False))
        print("Module 17 applies empirical null thresholds but does not produce final target claims or final FAP calibration.")
        """
    ),
]

nb["metadata"] = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    },
    "language_info": {
        "name": "python",
        "pygments_lexer": "ipython3",
    },
}

NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, NOTEBOOK_PATH)
print(f"Wrote {NOTEBOOK_PATH}")
