# Module 15 - NASA Target Expected Event S/N Screening

## Purpose

Module 15 uses Module 13 target parameters and Module 14 window/event sampling, then computes expected event S/N with the Module 6 WIDE/RED noise model. It does not run BLS, injection-recovery, null thresholds, or final detection.

## Inputs

- Module 14 target sampling summary: `outputs/tables/module14/module14_nasa_target_sampling_summary.csv`
- Module 14 epoch event sampling: `outputs/tables/module14/module14_nasa_epoch_projected_event_sampling.csv`
- Module 14 phase-averaged event sampling: `outputs/tables/module14/module14_nasa_phase_averaged_event_sampling.csv`
- 2028 pointing file used for recomputed phase WIDE/RED counts: `data/raw/pointing/2028.zip`
- Recomputed windows for phase S/N: True

## Noise Model

The calculation uses WIDE/RED fractional uncertainties from Module 6, Gaia G magnitude, and the solar `color_bin` fallback unless target colour information exists. The analytic expected event S/N formula is:

`S/N = depth * sqrt(n_wide / sigma_wide^2 + n_red / sigma_red^2)`

No random noise or synthetic flux is generated.

## Epoch-Projected S/N

Epoch-projected expected S/N is based on Module 14 epoch-projected in-event WIDE/RED counts. It inherits the first-pass ephemeris caveats from Module 14.

## Phase-Averaged S/N

Phase-averaged expected S/N is recomputed over random event phases with WIDE/RED event counts. It is useful for robustness and ephemeris uncertainty screening, but it is not detection probability.

## Screening Priority

The screening priority score is:

`0.50 * min(epoch_expected_event_snr / 10, 1) + 0.25 * min(phase_snr_median / 10, 1) + 0.15 * phase_fraction_snr_ge5 + 0.05 * min(log10(1 + n_observations) / 3, 1) + 0.05 * min(depth_flux / 0.01, 1)`

It is only used to rank targets for later BLS tests. It is not a detection score.

## Output Tables

- `outputs/tables/module15/module15_nasa_epoch_projected_expected_snr.csv` - 540 rows
- `outputs/tables/module15/module15_nasa_phase_averaged_expected_snr.csv` - 540 rows
- `outputs/tables/module15/module15_nasa_target_expected_snr_summary.csv` - 540 rows
- `outputs/tables/module15/module15_nasa_snr_screening_priority_top100.csv` - 100 rows
- `outputs/tables/module15/module15_nasa_snr_screening_priority_top25.csv` - 25 rows
- `outputs/tables/module15/module15_nasa_epoch_snr_ge5_targets.csv` - 18 rows
- `outputs/tables/module15/module15_nasa_epoch_snr_ge10_targets.csv` - 8 rows
- `outputs/tables/module15/module15_nasa_phase_median_snr_ge5_targets.csv` - 21 rows
- `outputs/tables/module15/module15_nasa_low_snr_or_no_event_targets.csv` - 505 rows
- `outputs/tables/module15/module15_nasa_summary_metrics.csv` - 1 rows
- `outputs/tables/module15/module15_nasa_snr_quality_flags_summary.csv` - 8 rows

## Output Figures

- `outputs/figures/module15/module15_nasa_depth_vs_gaia_g_screening_priority.png`
- `outputs/figures/module15/module15_nasa_duration_vs_epoch_snr.png`
- `outputs/figures/module15/module15_nasa_epoch_expected_snr_histogram.png`
- `outputs/figures/module15/module15_nasa_epoch_snr_vs_depth.png`
- `outputs/figures/module15/module15_nasa_epoch_snr_vs_gaia_g.png`
- `outputs/figures/module15/module15_nasa_epoch_snr_vs_period.png`
- `outputs/figures/module15/module15_nasa_epoch_vs_phase_snr.png`
- `outputs/figures/module15/module15_nasa_in_event_points_vs_epoch_snr.png`
- `outputs/figures/module15/module15_nasa_observations_vs_epoch_snr.png`
- `outputs/figures/module15/module15_nasa_phase_median_snr_histogram.png`
- `outputs/figures/module15/module15_nasa_phase_median_snr_vs_period.png`
- `outputs/figures/module15/module15_nasa_sky_distribution_colored_by_epoch_snr.png`
- `outputs/figures/module15/module15_nasa_sky_distribution_colored_by_phase_median_snr.png`
- `outputs/figures/module15/module15_nasa_snr_threshold_counts.png`
- `outputs/figures/module15/module15_nasa_top100_depth_vs_gaia_g_colored_by_epoch_snr.png`
- `outputs/figures/module15/module15_nasa_top25_priority_bar.png`

## Key Results

- Targets processed: 540
- Epoch expected S/N >= 3: 35
- Epoch expected S/N >= 5: 18
- Epoch expected S/N >= 7: 12
- Epoch expected S/N >= 10: 8
- Phase median expected S/N >= 3: 35
- Phase median expected S/N >= 5: 21
- Median epoch expected S/N: 0.198
- Max epoch expected S/N: 55.995
- Median phase median expected S/N: 0.217
- Max phase median expected S/N: 58.502

Top-25 S/N-screening priority targets:

| target_name | gaia_g_mag | depth_flux | epoch_expected_event_snr | phase_snr_median | snr_screening_score |
| --- | --- | --- | --- | --- | --- |
| WASP-76 b | 9.39507 | 0.01178 | 15.8685 | 15.4338 | 0.997251 |
| KELT-20 b | 7.57492 | 0.01309 | 55.9953 | 58.5021 | 0.996339 |
| TOI-1518 b | 8.89529 | 0.00988 | 15.1512 | 14.147 | 0.995073 |
| KELT-9 b | 7.57675 | 0.00677 | 39.8294 | 46.4944 | 0.979769 |
| MASCARA-1 b | 8.24243 | 0.006216 | 19.9459 | 19.0594 | 0.97658 |
| TOI-1431 b | 7.97561 | 0.005797 | 18.4114 | 16.9324 | 0.974684 |
| KELT-24 b | 8.23752 | 0.007573 | 12.5954 | 14.7763 | 0.972584 |
| HD 202772 A b | 8.22688 | 0.00467 | 18.4036 | 16.0404 | 0.970254 |
| KELT-17 b | 9.20887 | 0.00907 | 8.10677 | 10.2588 | 0.898321 |
| HD 1397 b | 7.59336 | 0.002037 | 8.11778 | 7.67172 | 0.801586 |
| HD 219134 b | 5.2402 | 0.000358 | 8.42338 | 7.5865 | 0.792778 |
| KELT-23 A b | 10.182 | 0.01864 | 7.12877 | 7.3258 | 0.782847 |
| HAT-P-70 b | 9.45174 | 0.008443 | 6.92728 | 7.47506 | 0.771806 |
| KELT-4 A b | 9.95702 | 0.01187 | 5.66008 | 6.53641 | 0.692074 |
| WASP-178 b | 9.91226 | 0.01243 | 5.89275 | 6.17656 | 0.686179 |
| KELT-19 A b | 9.86331 | 0.01148 | 4.58296 | 6.17914 | 0.599941 |
| AU Mic b | 7.84038 | 0.00249 | 6.33853 | 5.422 | 0.59924 |
| HD 219134 c | 5.2402 | 0.000318 | 5.45835 | 5.77903 | 0.567639 |
| WASP-85 A b | 10.6241 | 0.0187 | 4.19216 | 5.93204 | 0.546339 |
| HAT-P-69 b | 9.77332 | 0.007627 | 5.36741 | 4.60058 | 0.526358 |
| WASP-127 b | 10.054 | 0.01021 | 4.70408 | 4.68735 | 0.509101 |
| HD 17156 b | 8.03298 | 0.005493 | 3.48199 | 5.52436 | 0.467036 |
| TOI-1333 b | 9.35039 | 0.00555 | 4.50751 | 4.65561 | 0.458947 |
| HAT-P-32 b | 11.1335 | 0.02216 | 4.6509 | 4.15907 | 0.441327 |
| KELT-18 b | 10.1036 | 0.00716 | 4.19065 | 3.98955 | 0.410178 |

## Limitations

- No BLS recovery.
- No null thresholds.
- No false-alarm control.
- No final detectability.
- The `color_bin` fallback is simplified.
- Expected S/N assumes the catalogue event depth and duration are appropriate.
- Epoch-projected S/N inherits Module 14 ephemeris caveats.
- No stellar variability or real systematics model is included.

## Pipeline Continuation

Module 16 now runs limited BLS recovery for the top 25 S/N-screened NASA targets. See `docs/module16_nasa_priority_target_bls_recovery.md` and the README for the current full pipeline.
