# PhotSat Detectability

This repository contains a diagnostic pipeline for testing whether PhotSat-like observations can sample and recover transit- or eclipse-like events.

The project uses the 2028 pointing schedule, a simplified PhotSat field-of-view model, WIDE/RED photometric performance estimates, synthetic light curves, Box Least Squares (BLS) recovery tests, and NASA Exoplanet Archive target parameters.

The outputs should be read as simulation and recovery diagnostics. They are not detections in PhotSat data.

## Repository Layout

- `src/photsat/`: reusable pipeline code.
- `notebooks/`: module notebooks used to generate tables and figures.
- `tests/`: unit tests for the package code.
- `data/`: local input data and cached external catalogues.
- `outputs/tables/`: generated CSV outputs.
- `outputs/figures/`: generated figures.
- `outputs/experiments/`: supplemental experiment outputs.
- `docs/`: short written summaries for completed modules.

## Pipeline Summary

Modules 1-3 define the basic package utilities: coordinate handling, pointing-file I/O, FoV evaluation, and observation-window construction.

Modules 4-12 build the synthetic baseline workflow:

- compute a single-target observation window;
- estimate event sampling for periodic events;
- apply WIDE/RED noise estimates;
- inject box-shaped events into synthetic light curves;
- run BLS period recovery;
- expand the test into injection-recovery grids;
- sample representative sky positions;
- estimate no-signal BLS thresholds.

Supplemental notebooks test Monte Carlo phase averaging, brighter/deeper event settings, duration sweeps, and a Gaia-G-only recovery sweep.

Modules 13-17 add the NASA-target diagnostic workflow:

- inspect NASA Exoplanet Archive schemas and prepare a canonical target table;
- compute PhotSat observation windows for catalogue targets;
- estimate expected event S/N;
- run limited BLS recovery for selected high-priority targets;
- compare those recovery trials with target-specific no-signal thresholds.

## Module Index

| Module | Main purpose | Main notebook |
| --- | --- | --- |
| 1-3 | package utilities, FoV, and window helpers | package code in `src/photsat/` |
| 4 | single-target observation window | `notebooks/01_observation_window_single_target.ipynb` |
| 5 | event catch probability | `notebooks/02_periodic_event_catch_probability_single_target.ipynb` |
| 5b | Monte Carlo duration comparison | `notebooks/02b_periodic_event_catch_probability_monte_carlo_duration_comparison.ipynb` |
| 6 | WIDE/RED noise model | `notebooks/03_photsat_noise_model.ipynb` |
| 7 | synthetic light-curve injection | `notebooks/04_synthetic_light_curve_injection_single_target.ipynb` |
| 8 | single-target BLS recovery | `notebooks/05_bls_recovery_single_target.ipynb` |
| 9 | controlled injection-recovery grid | `notebooks/06_injection_recovery_grid_single_target.ipynb` |
| 10 | sky-position sampling | `notebooks/07_sky_position_sampling.ipynb` |
| 10b | duration-sweep sky sampling | `notebooks/07b_sky_position_sampling_bright_deep_duration_sweep.ipynb` |
| 11 | representative-position recovery | `notebooks/08_representative_position_injection_recovery.ipynb` |
| 11b | bright/deep/duration recovery sweep | `notebooks/08b_representative_position_injection_recovery_bright_deep_duration_sweep.ipynb` |
| 11c | Gaia-G-only recovery sweep | `notebooks/08c_g_magnitude_only_recovery_sweep.ipynb` |
| 12 | baseline null BLS thresholds | `notebooks/09_bls_null_thresholds.ipynb` |
| 12b | experiment null thresholds | `notebooks/09b_bls_null_thresholds_bright_deep_duration_sweep.ipynb` |
| 13 | NASA catalogue schema inspection | `notebooks/11_module13_nasa_catalogue_schema_inspection.ipynb` |
| 14 | NASA-target windows and event sampling | `notebooks/12_module14_nasa_target_windows_event_sampling.ipynb` |
| 15 | NASA-target expected S/N screening | `notebooks/13_module15_nasa_target_expected_snr_screening.ipynb` |
| 16 | priority-target BLS recovery | `notebooks/14_module16_nasa_priority_target_bls_recovery.ipynb` |
| 17 | target-specific null thresholds | `notebooks/15_module17_nasa_priority_target_null_thresholds.ipynb` |

## Data

Main local inputs:

- `data/raw/pointing/2028.zip`: monthly PhotSat pointing files for 2028.
- `data/raw/performance/Photsat_performances.pdf`: PhotSat performance information used by the noise model.
- `data/raw/docs/PhotSat_project.pdf`: project and pointing-data background.
- `data/external/nasa_exoplanet_archive/`: cached NASA Exoplanet Archive tables.

Generated outputs are stored under `outputs/tables/`, `outputs/figures/`, and `outputs/experiments/`.

## Selected Outputs

Useful generated tables include:

- `outputs/tables/module10_representative_positions.csv`
- `outputs/tables/module11_representative_position_recovery_trials.csv`
- `outputs/tables/module12_null_bls_thresholds.csv`
- `outputs/tables/module13/module13_nasa_targets_period_1_90d.csv`
- `outputs/tables/module14/module14_nasa_target_sampling_summary.csv`
- `outputs/tables/module15/module15_nasa_target_expected_snr_summary.csv`
- `outputs/tables/module15/module15_nasa_snr_screening_priority_top25.csv`
- `outputs/tables/module16/module16_nasa_target_recovery_trials.csv`
- `outputs/tables/module17/module17_nasa_module16_recovery_with_null_flags.csv`

The NASA-target branch currently uses 540 period-filtered catalogue targets for Modules 14-15. Module 16 runs 125 synthetic recovery trials for 25 selected targets, and Module 17 runs 1250 target-specific no-signal trials.

## Environment

Create the conda environment and install the package in editable mode:

```powershell
conda env create -f environment.yml
conda activate photsat
pip install -e .
```

Run the tests with:

```powershell
python -m pytest
```

The BLS code depends on `astropy`; it is included in `environment.yml`.

## Reproducing Outputs

The generated tables and figures are already present in `outputs/`. Rerun notebooks only when a specific output needs to be regenerated.

Use the cached NASA files in `data/external/nasa_exoplanet_archive/` unless the task explicitly requires a fresh download. The later BLS notebooks, especially Modules 16 and 17, take longer than the earlier geometry and timing notebooks.

## Assumptions and Limits

- The FoV model is simplified: square footprint, fixed roll assumption, and simplified WIDE/RED detector layout.
- The light curves are simulated from pointing windows and injected box-shaped events.
- BLS recovery is used as a diagnostic period-recovery test, not as a detection claim.
- Expected S/N is used for screening and prioritization only.
- q95/q99 null thresholds are empirical diagnostics, not a formal false-alarm calibration.
- NASA-target recovery uses catalogue parameters and simulated PhotSat light curves, not observed PhotSat fluxes.
- The project does not claim all-sky completeness.
- There is no full 540-target BLS brute-force recovery.
- Instrument systematics, overlap effects, detailed roll modelling, and a dedicated eclipsing-binary catalogue pipeline are outside the current implementation.
