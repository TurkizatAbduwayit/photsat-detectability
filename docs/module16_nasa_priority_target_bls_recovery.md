# Module 16 - NASA S/N-Priority Target BLS Recovery

## Purpose

Module 16 uses Module 15 S/N-priority NASA targets, generates synthetic PhotSat light curves using real catalogue parameters, and runs BLS period recovery. This is a limited target subset only. No null thresholds or final catalogue-level result are applied.

## Inputs

- Module 15 top-priority table: `outputs/tables/module15/module15_nasa_snr_screening_priority_top25.csv`
- Module 15 target expected S/N summary: `outputs/tables/module15/module15_nasa_target_expected_snr_summary.csv`
- 2028 pointing zip: `data/raw/pointing/2028.zip`
- Epoch projection caveat: epoch-projected recovery inherits Module 14 first-pass ephemeris/time-system assumptions. Detailed BJD/TDB/UTC and ephemeris uncertainty propagation are deferred.

## Target Selection

The default target set is the top25 S/N-screening priority table. This keeps Module 16 to a limited diagnostic subset instead of running the full 540-target catalogue. The selected targets include:

| target_name | snr_screening_rank | epoch_expected_event_snr | phase_snr_median |
| --- | --- | --- | --- |
| WASP-76 b | 1 | 15.8685 | 15.4338 |
| KELT-20 b | 2 | 55.9953 | 58.5021 |
| TOI-1518 b | 3 | 15.1512 | 14.147 |
| KELT-9 b | 4 | 39.8294 | 46.4944 |
| MASCARA-1 b | 5 | 19.9459 | 19.0594 |
| TOI-1431 b | 6 | 18.4114 | 16.9324 |
| KELT-24 b | 7 | 12.5954 | 14.7763 |
| HD 202772 A b | 8 | 18.4036 | 16.0404 |
| KELT-17 b | 9 | 8.10677 | 10.2588 |
| HD 1397 b | 10 | 8.11778 | 7.67172 |

## Simulation Method

Each trial uses the actual 2028 PhotSatFOV window, catalogue period/depth/duration/G magnitude, and the epoch projected relative to 2028-01-01. WIDE/RED-aware Gaussian noise is generated through the existing light-curve simulator. Random seeds used: [1, 2, 3, 4, 5].

## BLS Recovery Method

The BLS period grid spans 1-90 days with 5000 linearly spaced periods. The searched duration grid is `[0.02, 0.04, 0.06, 0.08, 0.1, 0.125, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]`. Primary recovery requires the best BLS period to be within 0.020 fractional error of the catalogue period with alias factor 1.0 only. Alias factors (0.5, 1.0, 2.0) are reported as diagnostics only.

## Output Tables

- `outputs/tables/module16/module16_nasa_priority_targets_used.csv` - 25 rows
- `outputs/tables/module16/module16_nasa_target_recovery_trial_grid.csv` - 125 rows
- `outputs/tables/module16/module16_nasa_target_recovery_trials.csv` - 125 rows
- `outputs/tables/module16/module16_nasa_target_recovery_summary_by_target.csv` - 25 rows
- `outputs/tables/module16/module16_nasa_target_recovery_summary_by_seed.csv` - 5 rows
- `outputs/tables/module16/module16_nasa_target_recovery_summary_by_snr_bin.csv` - 5 rows
- `outputs/tables/module16/module16_nasa_recovered_trials.csv` - 30 rows
- `outputs/tables/module16/module16_nasa_alias_diagnostic_recovered_trials.csv` - 12 rows
- `outputs/tables/module16/module16_nasa_nonrecovered_high_snr_trials.csv` - 63 rows
- `outputs/tables/module16/module16_nasa_skipped_or_error_trials.csv` - 0 rows
- `outputs/tables/module16/module16_nasa_case_study_trials.csv` - 6 rows
- `outputs/tables/module16/module16_nasa_summary_metrics.csv` - 1 rows
- `outputs/tables/module16/module16_case_study_periodograms.csv` - 30000 rows
- `outputs/tables/module16/module16_case_study_light_curves.csv` - 3591 rows

## Output Figures

- `outputs/figures/module16/module16_best_depth_snr_vs_epoch_snr.png`
- `outputs/figures/module16/module16_best_period_vs_injected_period.png`
- `outputs/figures/module16/module16_best_power_sde_vs_epoch_snr.png`
- `outputs/figures/module16/module16_case_study_bls_periodogram_HD_202772_A_b_seed1.png`
- `outputs/figures/module16/module16_case_study_bls_periodogram_KELT_20_b_seed1.png`
- `outputs/figures/module16/module16_case_study_bls_periodogram_KELT_9_b_seed1.png`
- `outputs/figures/module16/module16_case_study_bls_periodogram_MASCARA_1_b_seed1.png`
- `outputs/figures/module16/module16_case_study_bls_periodogram_TOI_1431_b_seed1.png`
- `outputs/figures/module16/module16_case_study_bls_periodogram_WASP_76_b_seed1.png`
- `outputs/figures/module16/module16_case_study_phase_folded_injected_HD_202772_A_b_seed1.png`
- `outputs/figures/module16/module16_case_study_phase_folded_injected_KELT_20_b_seed1.png`
- `outputs/figures/module16/module16_case_study_phase_folded_injected_KELT_9_b_seed1.png`
- `outputs/figures/module16/module16_case_study_phase_folded_injected_MASCARA_1_b_seed1.png`
- `outputs/figures/module16/module16_case_study_phase_folded_injected_TOI_1431_b_seed1.png`
- `outputs/figures/module16/module16_case_study_phase_folded_injected_WASP_76_b_seed1.png`
- `outputs/figures/module16/module16_case_study_phase_folded_recovered_HD_202772_A_b_seed1.png`
- `outputs/figures/module16/module16_case_study_phase_folded_recovered_KELT_20_b_seed1.png`
- `outputs/figures/module16/module16_case_study_phase_folded_recovered_KELT_9_b_seed1.png`
- `outputs/figures/module16/module16_case_study_phase_folded_recovered_MASCARA_1_b_seed1.png`
- `outputs/figures/module16/module16_case_study_phase_folded_recovered_TOI_1431_b_seed1.png`
- `outputs/figures/module16/module16_case_study_phase_folded_recovered_WASP_76_b_seed1.png`
- `outputs/figures/module16/module16_expected_snr_vs_n_in_event_points.png`
- `outputs/figures/module16/module16_high_snr_nonrecovered_targets.png`
- `outputs/figures/module16/module16_period_fractional_error_histogram.png`
- `outputs/figures/module16/module16_primary_vs_alias_diagnostic_recovery.png`
- `outputs/figures/module16/module16_recovered_targets_sky_distribution.png`
- `outputs/figures/module16/module16_recovery_by_snr_bin.png`
- `outputs/figures/module16/module16_recovery_fraction_by_target.png`
- `outputs/figures/module16/module16_recovery_fraction_vs_epoch_snr.png`
- `outputs/figures/module16/module16_recovery_fraction_vs_phase_median_snr.png`
- `outputs/figures/module16/module16_target_priority_vs_recovery.png`
- `outputs/figures/module16/module16_trial_status_counts.png`

## Key Results

- Selected targets: 25
- Trials: 125
- Ok / skipped / error trials: 125 / 0 / 0
- Primary period-recovered trials: 30
- Primary period-recovery fraction: 0.240
- Alias diagnostic recovered trials: 42
- Targets with at least one primary recovery: 10

Top recovered targets:

| target_name | recovery_fraction | n_period_recovered | epoch_expected_event_snr | snr_screening_rank |
| --- | --- | --- | --- | --- |
| KELT-20 b | 1 | 5 | 55.9953 | 2 |
| KELT-9 b | 1 | 5 | 39.8294 | 4 |
| HD 202772 A b | 1 | 5 | 18.4036 | 8 |
| HD 1397 b | 1 | 5 | 8.11778 | 10 |
| AU Mic b | 1 | 5 | 6.33853 | 17 |
| HD 219134 c | 0.2 | 1 | 5.45835 | 18 |
| HAT-P-69 b | 0.2 | 1 | 5.36741 | 20 |
| WASP-127 b | 0.2 | 1 | 4.70408 | 21 |
| TOI-1333 b | 0.2 | 1 | 4.50751 | 23 |
| KELT-18 b | 0.2 | 1 | 4.19065 | 25 |

High-S/N nonrecovered targets:

| target_name | epoch_expected_event_snr | best_period_days | period_days | best_power_sde |
| --- | --- | --- | --- | --- |
| MASCARA-1 b | 19.9459 | 6.44789 | 2.14877 | 9.70825 |
| TOI-1431 b | 18.4114 | 18.5543 | 2.65024 | 6.2577 |
| WASP-76 b | 15.8685 | 9.04721 | 1.80988 | 10.8797 |
| TOI-1518 b | 15.1512 | 5.70014 | 1.90261 | 8.91407 |
| KELT-24 b | 12.5954 | 11.0946 | 5.55149 | 5.11867 |
| HD 219134 b | 8.42338 | 9.27866 | 3.09293 | 10.2387 |
| KELT-17 b | 8.10677 | 9.24305 | 3.08017 | 5.03717 |
| KELT-23 A b | 7.12877 | 11.2727 | 2.25525 | 6.11663 |
| HAT-P-70 b | 6.92728 | 3.88418 | 2.74432 | 5.82314 |
| WASP-178 b | 5.89275 | 26.7618 | 3.34483 | 3.64544 |

## Interpretation

Period recovery tests whether the current pipeline can recover known catalogue event periods under simulated PhotSat sampling/noise. High expected S/N does not guarantee period recovery, because the window function, aliases, duration mismatch, and finite sampling can dominate. High-S/N nonrecovered targets are useful candidates for later diagnostic inspection. Recovered targets here are not final target claims because no null thresholds are applied.

## Limitations

- Synthetic light curves, not real PhotSat observations.
- Limited top25 target subset.
- No null threshold and no false-alarm control.
- No final catalogue-level result.
- Epoch projection inherits Module 14 caveats.
- Colour uses solar fallback unless real colour is available.
- No stellar variability or instrumental systematics.
- Random seeds are limited.

## Pipeline Continuation

Module 17 now runs target-specific no-signal null BLS thresholds for the Module 16 selected targets and applies empirical q95/q99 threshold flags. See `docs/module17_nasa_priority_target_null_thresholds.md` and the README for the current full pipeline.
