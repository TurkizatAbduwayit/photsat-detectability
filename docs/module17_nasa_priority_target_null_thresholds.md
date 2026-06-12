# Module 17 - Target-Specific Null BLS Thresholds for NASA Priority Targets

## Purpose

Module 17 follows the Module 16 limited BLS recovery experiment. It runs no-signal BLS trials for the same selected NASA S/N-priority targets, estimates target-specific q95/q99 empirical thresholds, and applies those thresholds to the Module 16 recovery rows. It does not produce final detections or final false-alarm probability calibration.

## Inputs

- Module 16 selected targets: `outputs/tables/module16/module16_nasa_priority_targets_used.csv`
- Module 16 recovery trials: `outputs/tables/module16/module16_nasa_target_recovery_trials.csv`
- 2028 pointing schedule: `data/raw/pointing/2028.zip`
- BLS configuration inherited from Module 16: 5000 periods from 1 to 90 days and duration grid `[0.02, 0.04, 0.06, 0.08, 0.1, 0.125, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]`

## Null Trial Method

Each null trial uses the same target sky position, PhotSatFOV observation window, Gaia G magnitude, color bin, noise model, and BLS search setup as Module 16, but sets `depth_flux = 0.0`. BLS still returns the strongest candidate in a pure-noise synthetic light curve.

## Threshold Definition

Thresholds are target-specific quantiles of successful no-signal BLS trials. The primary diagnostic thresholds are q99 of `best_power_sde` and q99 of `best_depth_snr`; q95 flags are also saved. A q99-passing recovery row is stronger than most no-signal peaks in this finite null sample, but this is not final false-alarm probability calibration.

## Applying Thresholds

A q99-thresholded period-recovery candidate requires:

- `period_recovered_within_tolerance == True`
- `best_power_sde >= target-specific q99 null SDE`
- `best_depth_snr >= target-specific q99 null depth-SNR`

## Output Tables

- `outputs\tables\module17\module17_nasa_null_targets_used.csv`: 25 rows, 149 columns
- `outputs\tables\module17\module17_nasa_target_null_trial_grid.csv`: 1250 rows, 25 columns
- `outputs\tables\module17\module17_nasa_target_null_bls_trials.csv`: 1250 rows, 45 columns
- `outputs\tables\module17\module17_nasa_target_null_thresholds.csv`: 25 rows, 27 columns
- `outputs\tables\module17\module17_nasa_module16_recovery_with_null_flags.csv`: 125 rows, 62 columns
- `outputs\tables\module17\module17_nasa_thresholded_recovery_summary_by_target.csv`: 25 rows, 26 columns
- `outputs\tables\module17\module17_nasa_thresholded_recovery_summary_by_snr_bin.csv`: 5 rows, 6 columns
- `outputs\tables\module17\module17_nasa_thresholded_recovery_summary_by_seed.csv`: 5 rows, 6 columns
- `outputs\tables\module17\module17_nasa_primary_recovery_passing_q99_null.csv`: 14 rows, 62 columns
- `outputs\tables\module17\module17_nasa_primary_recovery_passing_q95_null.csv`: 16 rows, 62 columns
- `outputs\tables\module17\module17_nasa_primary_recovery_failing_q99_null.csv`: 16 rows, 62 columns
- `outputs\tables\module17\module17_nasa_alias_diagnostic_recovery_passing_q99_null.csv`: 15 rows, 62 columns
- `outputs\tables\module17\module17_nasa_high_snr_nonrecovered_or_null_failing_trials.csv`: 76 rows, 62 columns
- `outputs\tables\module17\module17_nasa_null_skipped_or_error_trials.csv`: 0 rows, 45 columns
- `outputs\tables\module17\module17_nasa_threshold_case_study_trials.csv`: 6 rows, 63 columns
- `outputs\tables\module17\module17_nasa_summary_metrics.csv`: 1 rows, 29 columns

## Output Figures

- `outputs\figures\module17\module17_null_best_power_sde_distribution.png`
- `outputs\figures\module17\module17_null_best_depth_snr_distribution.png`
- `outputs\figures\module17\module17_target_null_sde_q99_by_target.png`
- `outputs\figures\module17\module17_target_null_depth_snr_q99_by_target.png`
- `outputs\figures\module17\module17_recovery_sde_vs_target_q99_threshold.png`
- `outputs\figures\module17\module17_recovery_depth_snr_vs_target_q99_threshold.png`
- `outputs\figures\module17\module17_primary_recovery_vs_q99_thresholded_recovery_by_target.png`
- `outputs\figures\module17\module17_recovery_fraction_bars_by_target.png`
- `outputs\figures\module17\module17_thresholded_recovery_by_snr_bin.png`
- `outputs\figures\module17\module17_q99_passing_candidates_best_period_vs_injected_period.png`
- `outputs\figures\module17\module17_period_recovered_failing_q99_sde.png`
- `outputs\figures\module17\module17_q99_threshold_vs_n_observations.png`
- `outputs\figures\module17\module17_q99_threshold_vs_epoch_snr.png`
- `outputs\figures\module17\module17_trial_status_counts_null.png`
- `outputs\figures\module17\module17_module16_flag_counts_after_thresholding.png`
- `outputs\figures\module17\module17_selected_targets_sky_q99_recovery.png`
- `outputs\figures\module17\module17_case_study_period_recovered_pass_q99_KELT-20_b_seed2.png`
- `outputs\figures\module17\module17_case_study_period_recovered_pass_q99_KELT-9_b_seed1.png`
- `outputs\figures\module17\module17_case_study_period_recovered_pass_q99_HD_202772_A_b_seed1.png`
- `outputs\figures\module17\module17_case_study_period_recovered_fail_q99_KELT-20_b_seed1.png`
- `outputs\figures\module17\module17_case_study_period_recovered_fail_q99_HD_202772_A_b_seed4.png`
- `outputs\figures\module17\module17_case_study_period_recovered_fail_q99_HD_1397_b_seed1.png`

## Key Results

- Selected targets: 25
- Null trials: 1250
- Successful null trials: 1250
- Skipped null trials: 0
- Error null trials: 0
- Target q99 SDE range: 7.588 to 10.462; median 8.853
- Target q99 depth-SNR range: 5.461 to 5.986; median 5.668
- Module 16 primary period-recovered rows: 30
- Primary period-recovered rows passing q95 thresholds: 16
- Primary period-recovered rows passing q99 thresholds: 14
- Targets with at least one q99-thresholded primary period recovery: 4
- q99-thresholded target names: KELT-20 b, KELT-9 b, HD 202772 A b, AU Mic b

## Interpretation

Some Module 16 period recoveries can fail the target-specific null thresholds. High expected S/N is helpful but does not guarantee robustness against BLS peaks produced by the target window function and noise. q99-thresholded rows are candidates for further inspection, not final detections.

## Limitations

- The null sample uses 50 seeds per target, so q99 from this sample is coarse.
- This is not final false-alarm probability calibration.
- The light curves are synthetic; no real PhotSat observations are used.
- The noise model does not include stellar variability or full instrumental systematics.
- The run is limited to the Module 16 selected priority subset, not the full catalogue.
- Epoch projection caveats from Modules 14 and 16 still apply.
- No all-catalogue completeness or all-sky completeness claim is made.

## Recommended Next Step

Use the existing Module 17 outputs for final presentation/report preparation. Inspect q99-passing rows and high-S/N failing rows with the saved periodogram case studies, alias diagnostics, and phase-folded light curves. Expand null seeds or add new science modules only if requested by the supervisor.
