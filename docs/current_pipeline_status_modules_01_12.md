# PhotSat Detectability Pipeline Status Through Module 12

This document records the baseline Modules 01-12 status. The project now continues through Modules 13-17; see the module13-17 docs and README for the current full pipeline.

## Executive Summary

Modules 1-12 are completed as a baseline workflow. Within this baseline, the pipeline remains synthetic and representative-position based. It is not an all-sky final detectability estimate. The empirical q95/q99 null thresholds are first-pass workflow thresholds, not final false-alarm-probability calibration.

## Baseline Pipeline Diagram

1. Coordinate geometry and pointing I/O
2. PhotSatFOV observation windows
3. Single-target event timing, noise, injection, and BLS recovery
4. Controlled injection-recovery grids
5. Sky-position sampling and representative-position recovery
6. No-signal BLS null thresholds and stricter diagnostic detection flags

## Module-by-Module Status Table

| module_number | module_name | status | notes |
| --- | --- | --- | --- |
| 1 | Coordinate geometry | complete | Expected items present. No baseline output files are expected for this source-only module. |
| 2 | Pointing data I/O | complete | Expected items present. No baseline output files are expected for this source-only module. |
| 3 | PhotSatFOV and observation windows | complete | Expected items present. No baseline output files are expected for this source-only module. |
| 4 | Single-target observation window | complete | Expected items present. |
| 5 | Periodic event catch probability | complete | Expected items present. |
| 6 | PhotSat photometric noise model | complete | Expected items present. |
| 7 | Synthetic noisy light-curve injection | complete | Expected items present. |
| 8 | BLS recovery | complete | Expected items present. |
| 9 | Controlled injection-recovery grid | complete | Expected items present. |
| 10 | Sky-position sampling | complete | Expected items present. |
| 11 | Representative-position injection recovery | complete | Expected items present. |
| 12 | Null BLS false-alarm thresholds | complete | Expected items present. |

## Core Outputs Generated

- Baseline tables inventoried: 42
- Baseline figures inventoried: 40
- Supplemental experiments found: 3

## Key Numerical Results

| area | metric | value | notes |
| --- | --- | --- | --- |
| Module 4 | sanity_target_n_observations | 963 |  |
| Module 4 | sanity_target_n_wide_observations | 414 |  |
| Module 4 | sanity_target_n_red_observations | 549 |  |
| Module 4 | sanity_target_max_gap_days | 96.52851851851852 |  |
| Module 9 | total_trials | 162 |  |
| Module 9 | ok_trials | 162 |  |
| Module 9 | n_period_recovered | 7 |  |
| Module 9 | overall_recovery_fraction | 0.043209876543209874 |  |
| Module 9 | depth50_reached_count | 1 |  |
| Module 9 | depth90_reached_count | 0 |  |
| Module 10 | n_sky_positions | 73 |  |
| Module 10 | n_representative_positions | 5 |  |
| Module 10 | n_observations_min | 501 |  |
| Module 10 | n_observations_median | 556.0 |  |
| Module 10 | n_observations_max | 963 |  |
| Module 10 | max_gap_days_min | 2.835775462962963 |  |
| Module 10 | max_gap_days_median | 4.9736921296296295 |  |
| Module 10 | max_gap_days_max | 102.78395833333332 |  |
| Module 10 | wide_fraction_min | 0.4299065420560747 |  |
| Module 10 | wide_fraction_median | 0.4986522911051212 |  |
| Module 10 | wide_fraction_max | 0.5231316725978647 |  |
| Module 11 | n_trials | 120 |  |
| Module 11 | ok_trials | 120 |  |
| Module 11 | n_period_recovered | 4 |  |
| Module 11 | overall_recovery_fraction | 0.03333333333333333 |  |
| Module 11 | positions_with_nonzero_recovery | 2 |  |
| Module 11 | depth50_reached_count | 3 |  |
| Module 11 | depth90_reached_count | 0 |  |
| Module 12 | n_null_trials | 200 |  |
| Module 12 | n_successful_null_trials | 200 |  |
| Module 12 | n_period_recovered_from_module11 | 4 |  |
| Module 12 | n_passing_null_sde | 0 |  |
| Module 12 | n_passing_null_depth_snr | 25 |  |
| Module 12 | n_detected_with_null_threshold | 0 |  |
| Module 12 | overall_detection_fraction_with_null_threshold | 0.0 |  |
| Supplemental Module 5b | duration_hours_values | [1.0, 6.0, 12.0] |  |
| Supplemental Module 5b | n_periods | 180 |  |
| Supplemental Module 5b | n_random_phases | 2000 |  |
| Supplemental Module 11b | n_trials | 480 |  |
| Supplemental Module 11b | overall_period_recovery_fraction | 0.225 |  |
| Supplemental Module 12b | n_null_trials | 400 |  |
| Supplemental Module 12b | n_detected_with_null_threshold | 3 |  |
| Supplemental Module 11c | G_values_tested | 6\|7\|8\|9\|10\|11\|12\|13\|14 |  |
| Supplemental Module 11c | n_trials | 450 |  |
| Supplemental Module 11c | overall_recovery_fraction | 0.4 |  |

## Main Scientific Interpretation

The current outputs show that PhotSat sampling geometry and observation window structure strongly affect event catch and period recovery. Module 10 identifies representative sky positions with different coverage patterns. Module 11 shows period recovery over those representative positions for synthetic injected events. Module 12 applies stricter no-signal BLS metric thresholds as a workflow diagnostic.

## What These Results Do NOT Mean

- They are not real catalogue-level target detections.
- They are not an all-sky final detectability or completeness estimate.
- They do not include final false-alarm-probability calibration.
- Representative-position results should not be described as all-sky results.

## Supplemental Experiments

| experiment_name | table_count | figure_count | notebook_paths | notes |
| --- | --- | --- | --- | --- |
| module5_monte_carlo_duration_comparison | 3 | 5 | notebooks/02b_periodic_event_catch_probability_monte_carlo_duration_comparison.ipynb | Module 5 timing diagnostic using Monte Carlo random phase sampling; not a baseline replacement. |
| bright_g_depth10_duration_sweep | 22 | 29 | notebooks/07b_sky_position_sampling_bright_deep_duration_sweep.ipynb\|notebooks/08b_representative_position_injection_recovery_bright_deep_duration_sweep.ipynb\|notebooks/09b_bls_null_thresholds_bright_deep_duration_sweep.ipynb | Supplemental bright/deep/duration sensitivity diagnostics for Modules 10-12; not baseline replacement. |
| g_magnitude_only_sweep | 8 | 9 | notebooks/08c_g_magnitude_only_recovery_sweep.ipynb | Supplemental Module 11 G-magnitude-only representative-position period-recovery diagnostic. |

## Current Limitations

- The workflow uses synthetic injections and representative positions.
- Catalogue schemas and target-level NASA diagnostics are outside Modules 1-12 and are handled later in Modules 13-17.
- Empirical null thresholds are limited first-pass diagnostics.
- Sky-position sampling is diagnostic rather than a final full-sky completeness model.

## Historical Next Step After Module 12

The planned next step after this baseline was catalogue schema inspection and target-level evaluation. That work is now implemented in Modules 13-17; see the current README and module-specific docs for the full status.

## Missing Project Structure Items

None.

## Missing Selected Figures

None.
