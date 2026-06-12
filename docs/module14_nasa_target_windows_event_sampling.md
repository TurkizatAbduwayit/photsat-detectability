# Module 14 - NASA Target PhotSatFOV Windows and Event Sampling

## Purpose

Module 14 uses the real NASA target table prepared by Module 13, computes 2028 PhotSatFOV observation windows, and evaluates event sampling diagnostics. It does not run noise modelling, synthetic injection, BLS recovery, null thresholds, or final catalogue detectability.

## Input Data

- Module 13 target file used: `outputs/tables/module13/module13_nasa_targets_period_1_90d.csv`
- Input targets: 540
- Unique sky positions: 452
- Required fields: target name/id, RA, Dec, Gaia G magnitude, period, duration, and depth.

## Epoch Handling

`epoch_raw_value` is treated as a JD-like day count when finite and greater than 2,000,000. The relative epoch is computed modulo the period with respect to 2028-01-01. This is a first-pass timing diagnostic. Detailed BJD/TDB/UTC alignment and ephemeris uncertainty propagation are deferred.

The epoch-projected sampling uses the catalogue transit midpoint as a JD-like day count and reduces it modulo the period relative to 2028-01-01. This is a first-pass timing diagnostic; detailed ephemeris uncertainty and time-system propagation are deferred.

## Phase-Averaged Sampling

Random phases are sampled uniformly for each target. This is useful because some catalogue ephemerides may be uncertain by 2028. The phase-averaged catch probability is a timing/window diagnostic, not actual detection probability.

## Output Tables

- `outputs/tables/module14/module14_nasa_input_targets_used.csv` - 540 rows
- `outputs/tables/module14/module14_nasa_unique_sky_positions.csv` - 452 rows
- `outputs/tables/module14/module14_nasa_unique_position_window_summary.csv` - 452 rows
- `outputs/tables/module14/module14_nasa_target_window_summary.csv` - 540 rows
- `outputs/tables/module14/module14_nasa_epoch_projected_event_sampling.csv` - 540 rows
- `outputs/tables/module14/module14_nasa_phase_averaged_event_sampling.csv` - 540 rows
- `outputs/tables/module14/module14_nasa_target_sampling_summary.csv` - 540 rows
- `outputs/tables/module14/module14_nasa_candidate_priority_top100.csv` - 100 rows
- `outputs/tables/module14/module14_nasa_candidate_priority_top25.csv` - 25 rows
- `outputs/tables/module14/module14_nasa_targets_no_observations.csv` - 0 rows
- `outputs/tables/module14/module14_nasa_targets_with_epoch_ge1_event_point.csv` - 500 rows
- `outputs/tables/module14/module14_nasa_targets_with_phase_avg_ge1_nonzero.csv` - 540 rows
- `outputs/tables/module14/module14_nasa_summary_metrics.csv` - 1 rows
- `outputs/tables/module14/module14_nasa_epoch_projection_caveats.csv` - 4 rows

## Output Figures

- `outputs/figures/module14/module14_nasa_depth_vs_gaia_g_colored_by_phase_avg_ge1.png`
- `outputs/figures/module14/module14_nasa_epoch_ge1_sky_distribution.png`
- `outputs/figures/module14/module14_nasa_epoch_projected_n_in_event_histogram.png`
- `outputs/figures/module14/module14_nasa_max_gap_histogram.png`
- `outputs/figures/module14/module14_nasa_observation_count_histogram.png`
- `outputs/figures/module14/module14_nasa_observations_vs_phase_avg_ge1_probability.png`
- `outputs/figures/module14/module14_nasa_period_vs_epoch_projected_n_in_event.png`
- `outputs/figures/module14/module14_nasa_period_vs_phase_avg_ge1_probability.png`
- `outputs/figures/module14/module14_nasa_phase_avg_ge1_probability_histogram.png`
- `outputs/figures/module14/module14_nasa_phase_avg_vs_epoch_projected_sampling.png`
- `outputs/figures/module14/module14_nasa_sky_distribution_colored_by_observations.png`
- `outputs/figures/module14/module14_nasa_top100_sky_distribution.png`
- `outputs/figures/module14/module14_nasa_top25_depth_vs_gaia_g.png`
- `outputs/figures/module14/module14_nasa_wide_fraction_histogram.png`

## Key Results

- Targets with PhotSatFOV observations: 540 / 540 (1.000)
- Targets without observations: 0
- Targets with epoch-projected >=1 event point: 500 / 540 (0.926)
- Targets with phase-averaged >=1 catch probability > 0: 540 / 540 (1.000)
- Top-25 sampling-priority table: `outputs/tables/module14/module14_nasa_candidate_priority_top25.csv`

Top sampling-priority preview names:

| target_name | host_name | ra_deg | dec_deg | gaia_g_mag | period_days | duration_days | depth_flux | sampling_priority_score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| WASP-76 b | nan | 26.6329 | 2.70039 | 9.39507 | 1.80988 | 0.158333 | 0.01178 | 7.70876 |
| WASP-127 b | nan | 160.559 | -3.835 | 10.054 | 4.17806 | 0.18137 | 0.01021 | 7.69799 |
| KELT-4 A b | nan | 157.063 | 25.5731 | 9.95702 | 2.98959 | 0.14428 | 0.01187 | 7.69615 |
| WASP-85 A b | nan | 175.908 | 6.56378 | 10.6241 | 2.65568 | 0.10816 | 0.0187 | 7.69524 |
| KELT-20 b | nan | 294.661 | 31.2192 | 7.57492 | 3.47411 | 0.14898 | 0.01309 | 7.69508 |
| KELT-19 A b | nan | 111.51 | 7.61578 | 9.86331 | 4.61171 | 0.1831 | 0.01148 | 7.68972 |
| WASP-178 b | nan | 227.27 | -42.705 | 9.91226 | 3.34483 | 0.1446 | 0.01243 | 7.68066 |
| HAT-P-20 b | nan | 111.916 | 24.3361 | 10.9903 | 2.87532 | 0.077 | 0.009898 | 7.6769 |
| WASP-75 b | nan | 342.386 | -10.6755 | 11.3347 | 2.48419 | 0.0822 | 0.0107 | 7.67398 |
| KELT-23 A b | nan | 232.147 | 66.3587 | 10.182 | 2.25525 | 0.09921 | 0.01864 | 7.6736 |

## Scientific Interpretation

These outputs show which real NASA targets are geometrically sampled by the 2028 PhotSat pointing schedule, which have at least one sampled transit-like event under first-pass epoch projection, and which retain nonzero timing catch probability under random phase averaging. They are still only timing/window sampling diagnostics.

## Limitations

- No noise model.
- No BLS recovery.
- No null thresholds.
- No final detectability.
- No ephemeris uncertainty propagation.
- No real systematics model.
- NASA transit parameters are heterogeneous literature values.

## Pipeline Continuation

Module 15 now computes real-target expected event S/N using the Module 6 WIDE/RED noise model and the Module 14 in-event WIDE/RED counts. See `docs/module15_nasa_target_expected_snr_screening.md` and the README for the current full pipeline.
