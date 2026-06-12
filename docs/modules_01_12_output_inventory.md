# Modules 01-12 Output Inventory

This document inventories source files, tests, notebooks, tables, and figures for the completed baseline workflow through Module 12.

This is a baseline output inventory only. The project now continues through Modules 13-17; see the module13-17 docs and README for the current full pipeline.

## Module 1: Coordinate geometry

Role: Coordinate transforms and angular geometry helpers.

Source files: src/photsat/coordinates.py

Tests: tests/test_coordinates.py

Notebooks: Not applicable.

Tables: none inventoried.

Figures: none inventoried.

Missing or partial outputs: none.

## Module 2: Pointing data I/O

Role: Read and validate PhotSat pointing files.

Source files: src/photsat/io.py

Tests: tests/test_io.py

Notebooks: Not applicable.

Tables: none inventoried.

Figures: none inventoried.

Missing or partial outputs: none.

## Module 3: PhotSatFOV and observation windows

Role: PhotSat FoV model and target observation-window extraction.

Source files: src/photsat/fov.py, src/photsat/window.py

Tests: tests/test_fov.py, tests/test_window.py

Notebooks: Not applicable.

Tables: none inventoried.

Figures: none inventoried.

Missing or partial outputs: none.

## Module 4: Single-target observation window

Role: Sanity target PhotSatFOV observation-window summary.

Source files: Not applicable.

Tests: Not applicable.

Notebooks: notebooks/01_observation_window_single_target.ipynb

| filename | n_rows | n_columns | notes |
| --- | --- | --- | --- |
| module4_fov_geometry_parameters.csv | 6 | 5 |  |
| module4_single_target_band_counts.csv | 2 | 2 |  |
| module4_single_target_monthly_counts.csv | 12 | 4 |  |
| module4_single_target_summary.csv | 1 | 19 |  |

| filename | image_width_px | image_height_px | notes |
| --- | --- | --- | --- |
| single_target_fov_footprint.png | 1200 | 1200 |  |
| single_target_gap_histogram.png | 1600 | 1000 |  |
| single_target_monthly_counts.png | 2000 | 800 |  |
| single_target_yearly_timeline.png | 2400 | 600 |  |

Missing or partial outputs: none.

## Module 5: Periodic event catch probability

Role: Window-level periodic event timing and catch probability.

Source files: src/photsat/events.py

Tests: tests/test_events.py

Notebooks: notebooks/02_periodic_event_catch_probability_single_target.ipynb

| filename | n_rows | n_columns | notes |
| --- | --- | --- | --- |
| module5_epoch_criteria_summary.csv | 4 | 7 |  |
| module5_period_grid_catch_probability_d6h.csv | 60 | 6 |  |
| module5_trial_event_summary.csv | 1 | 13 |  |

| filename | image_width_px | image_height_px | notes |
| --- | --- | --- | --- |
| single_target_period_catch_probability_d6h.png | 1800 | 900 |  |
| single_target_phase_event_window_p30_d6h.png | 1800 | 700 |  |

Missing or partial outputs: none.

## Module 6: PhotSat photometric noise model

Role: Band-aware noise and event S/N calculations.

Source files: src/photsat/noise.py

Tests: tests/test_noise.py

Notebooks: notebooks/03_photsat_noise_model.ipynb

| filename | n_rows | n_columns | notes |
| --- | --- | --- | --- |
| module6_band_aware_depth_thresholds.csv | 251 | 8 |  |
| module6_band_aware_event_snr_grid.csv | 1255 | 9 |  |
| module6_noise_coefficients.csv | 13 | 9 |  |
| module6_wide_red_noise_grid.csv | 502 | 5 |  |

| filename | image_width_px | image_height_px | notes |
| --- | --- | --- | --- |
| band_aware_depth_threshold.png | 1600 | 1000 |  |
| band_aware_event_snr.png | 1600 | 1000 |  |
| wide_red_sigma_mag_vs_gaia_g.png | 1600 | 1000 |  |

Missing or partial outputs: none.

## Module 7: Synthetic noisy light-curve injection

Role: Generate synthetic single-target PhotSat light curves.

Source files: src/photsat/lightcurve.py

Tests: tests/test_lightcurve.py

Notebooks: notebooks/04_synthetic_light_curve_injection_single_target.ipynb

| filename | n_rows | n_columns | notes |
| --- | --- | --- | --- |
| module7_synthetic_light_curve_single_target.csv | 963 | 19 |  |
| module7_synthetic_light_curve_summary.csv | 1 | 23 |  |

| filename | image_width_px | image_height_px | notes |
| --- | --- | --- | --- |
| in_event_points_by_band.png | 1200 | 800 |  |
| noise_sigma_by_band.png | 1400 | 1000 |  |
| synthetic_light_curve_phase_folded.png | 1600 | 1000 |  |
| synthetic_light_curve_time_series.png | 2000 | 1000 |  |

Missing or partial outputs: none.

## Module 8: BLS recovery

Role: Run BLS periodograms and assess period recovery.

Source files: src/photsat/recovery.py

Tests: tests/test_recovery.py

Notebooks: notebooks/05_bls_recovery_single_target.ipynb

| filename | n_rows | n_columns | notes |
| --- | --- | --- | --- |
| module8_bls_periodogram_single_target.csv | 5000 | 11 |  |
| module8_bls_recovery_summary.csv | 1 | 27 |  |
| module8_bls_top_candidates.csv | 20 | 11 |  |
| module8_light_curve_with_bls_model.csv | 963 | 21 |  |

| filename | image_width_px | image_height_px | notes |
| --- | --- | --- | --- |
| bls_periodogram.png | 2000 | 1000 |  |
| bls_periodogram_zoom_injected_period.png | 2000 | 1000 |  |
| phase_folded_injected_period.png | 1600 | 1000 |  |
| phase_folded_recovered_period.png | 1600 | 1000 |  |

Missing or partial outputs: none.

## Module 9: Controlled injection-recovery grid

Role: Single-target injection-recovery grid across event parameters.

Source files: src/photsat/injection_recovery.py

Tests: tests/test_injection_recovery.py

Notebooks: notebooks/06_injection_recovery_grid_single_target.ipynb

| filename | n_rows | n_columns | notes |
| --- | --- | --- | --- |
| module9_single_target_depth50_thresholds.csv | 9 | 8 |  |
| module9_single_target_depth90_thresholds.csv | 9 | 8 |  |
| module9_single_target_injection_recovery_trials.csv | 162 | 27 |  |
| module9_single_target_recovery_summary_grid.csv | 27 | 13 |  |

| filename | image_width_px | image_height_px | notes |
| --- | --- | --- | --- |
| expected_snr_depth_period.png | 1400 | 1000 |  |
| recovery_fraction_depth_magnitude.png | 1400 | 1000 |  |
| recovery_fraction_depth_period.png | 1400 | 1000 |  |
| recovery_fraction_vs_expected_snr.png | 1400 | 1000 |  |

Missing or partial outputs: none.

## Module 10: Sky-position sampling

Role: Representative sky-position windows and event sampling.

Source files: src/photsat/sky_sampling.py

Tests: tests/test_sky_sampling.py

Notebooks: notebooks/07_sky_position_sampling.ipynb

| filename | n_rows | n_columns | notes |
| --- | --- | --- | --- |
| module10_representative_positions.csv | 5 | 23 |  |
| module10_sky_position_event_sampling_epoch_grid.csv | 2190 | 16 |  |
| module10_sky_position_event_sampling_summary.csv | 219 | 17 |  |
| module10_sky_position_grid.csv | 73 | 3 |  |
| module10_sky_position_window_summary.csv | 73 | 22 |  |

| filename | image_width_px | image_height_px | notes |
| --- | --- | --- | --- |
| representative_position_windows.png | 1800 | 960 |  |
| representative_positions.png | 1600 | 960 |  |
| sky_position_event_catch_p30d_d6h.png | 1600 | 960 |  |
| sky_position_max_gap_days.png | 1600 | 960 |  |
| sky_position_n_observations.png | 1600 | 960 |  |
| sky_position_wide_fraction.png | 1600 | 960 |  |

Missing or partial outputs: none.

## Module 11: Representative-position injection recovery

Role: Injection-recovery across selected representative positions.

Source files: src/photsat/position_recovery.py

Tests: tests/test_position_recovery.py

Notebooks: notebooks/08_representative_position_injection_recovery.ipynb

| filename | n_rows | n_columns | notes |
| --- | --- | --- | --- |
| module11_representative_position_depth50_thresholds.csv | 30 | 11 |  |
| module11_representative_position_depth90_thresholds.csv | 30 | 11 |  |
| module11_representative_position_level_summary.csv | 5 | 20 |  |
| module11_representative_position_recovery_summary.csv | 60 | 18 |  |
| module11_representative_position_recovery_trials.csv | 120 | 37 |  |
| module11_representative_position_trial_grid.csv | 120 | 18 |  |
| module11_representative_position_window_summary_used.csv | 5 | 23 |  |

| filename | image_width_px | image_height_px | notes |
| --- | --- | --- | --- |
| coverage_vs_recovery_fraction.png | 1200 | 900 |  |
| max_gap_vs_recovery_fraction.png | 1200 | 900 |  |
| overall_recovery_fraction_by_position.png | 1600 | 900 |  |
| recovery_fraction_position_depth.png | 1300 | 900 |  |
| recovery_fraction_position_period.png | 1300 | 900 |  |
| recovery_fraction_vs_expected_snr_by_position.png | 1200 | 900 |  |

Missing or partial outputs: none.

## Module 12: Null BLS false-alarm thresholds

Role: Empirical no-signal BLS thresholds and stricter detection flags.

Source files: src/photsat/null_thresholds.py

Tests: tests/test_null_thresholds.py

Notebooks: notebooks/09_bls_null_thresholds.ipynb

| filename | n_rows | n_columns | notes |
| --- | --- | --- | --- |
| module12_depth50_thresholds_with_null_detection.csv | 30 | 11 |  |
| module12_depth90_thresholds_with_null_detection.csv | 30 | 11 |  |
| module12_detection_summary_with_null_thresholds.csv | 60 | 19 |  |
| module12_null_bls_thresholds.csv | 10 | 21 |  |
| module12_null_bls_trials.csv | 200 | 53 |  |
| module12_null_trial_grid.csv | 40 | 8 |  |
| module12_position_level_detection_summary.csv | 5 | 21 |  |
| module12_representative_position_recovery_with_null_flags.csv | 120 | 45 |  |
| module12_representative_position_window_summary_used.csv | 5 | 23 |  |

| filename | image_width_px | image_height_px | notes |
| --- | --- | --- | --- |
| detection_fraction_position_depth_with_null_threshold.png | 1300 | 900 |  |
| detection_fraction_position_period_with_null_threshold.png | 1300 | 900 |  |
| null_best_depth_snr_distribution.png | 1200 | 900 |  |
| null_best_power_sde_distribution.png | 1200 | 900 |  |
| null_sde_q99_by_position.png | 1600 | 900 |  |
| period_recovery_vs_null_threshold_detection.png | 1200 | 900 |  |
| recovery_sde_vs_null_threshold.png | 1200 | 900 |  |

Missing or partial outputs: none.
