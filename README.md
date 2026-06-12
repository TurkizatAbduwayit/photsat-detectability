# PhotSat Detectability

## Project Overview

This project estimates PhotSat's ability to catch and recover transit-like or eclipse-like events. The current implementation uses the 2028 pointing schedule, a simplified PhotSat field-of-view model, WIDE/RED photometric performance, synthetic light curves, Box Least Squares (BLS) recovery tests, and NASA Exoplanet Archive target parameters.

The results are diagnostics, not confirmed detections. The FoV model is simplified, the light curves are simulated, and the NASA-target part uses catalogue parameters to simulate PhotSat light curves rather than real PhotSat observed fluxes.

## Current Status

Modules 1-17 are implemented. The project has moved beyond the old Modules 1-12 baseline:

- Modules 1-12 build the baseline synthetic detectability workflow.
- Supplemental experiments test Monte Carlo event-duration effects, bright/deep/duration recovery, null thresholds for that sweep, and Gaia-G-only recovery.
- Modules 13-17 add a real-target diagnostic pipeline based on NASA Exoplanet Archive tables.

The project is ready for final presentation and report preparation after documentation cleanup. The recommended next step is not a new science module unless the supervisor asks for one.

## What The Pipeline Does

The current pipeline:

- Reads 2028 monthly pointing files.
- Computes target observation windows using a simplified `PhotSatFOV` model.
- Assigns WIDE/RED band labels.
- Estimates event catch probability.
- Applies WIDE/RED photometric noise.
- Injects box-shaped transit/eclipse-like events.
- Runs BLS period recovery.
- Runs injection-recovery grids.
- Samples representative sky positions.
- Estimates null BLS thresholds.
- Builds NASA Exoplanet Archive target tables.
- Screens NASA targets by expected S/N.
- Runs limited BLS recovery for top-priority NASA targets.
- Applies target-specific null thresholds.

## Module Summary

| Module | Purpose | Main code/notebook | Main outputs | Status |
| --- | --- | --- | --- | --- |
| 1 | Coordinate geometry | `src/photsat/coordinates.py` | helper functions and tests | implemented |
| 2 | 2028 pointing I/O | `src/photsat/io.py` | pointing-table readers | implemented |
| 3 | PhotSat FoV and windows | `src/photsat/fov.py`, `src/photsat/window.py` | target window helpers | implemented |
| 4 | Single-target observation window | `notebooks/01_observation_window_single_target.ipynb` | `outputs/tables/module4_*`, `outputs/figures/module4/` | implemented |
| 5 | Periodic event catch probability | `notebooks/02_periodic_event_catch_probability_single_target.ipynb` | `outputs/tables/module5_*`, `outputs/figures/module5/` | implemented |
| 6 | WIDE/RED noise model | `notebooks/03_photsat_noise_model.ipynb` | `outputs/tables/module6_*`, `outputs/figures/module6/` | implemented |
| 7 | Synthetic light-curve injection | `src/photsat/lightcurve.py`, `notebooks/04_synthetic_light_curve_injection_single_target.ipynb` | `outputs/tables/module7_*`, `outputs/figures/module7/` | implemented |
| 8 | Single-target BLS recovery | `src/photsat/recovery.py`, `notebooks/05_bls_recovery_single_target.ipynb` | `outputs/tables/module8_*`, `outputs/figures/module8/` | implemented |
| 9 | Controlled injection-recovery grid | `src/photsat/injection_recovery.py`, `notebooks/06_injection_recovery_grid_single_target.ipynb` | `outputs/tables/module9_*`, `outputs/figures/module9/` | implemented |
| 10 | Sky-position sampling | `src/photsat/sky_sampling.py`, `notebooks/07_sky_position_sampling.ipynb` | `outputs/tables/module10_*`, `outputs/figures/module10/` | implemented |
| 11 | Representative-position recovery | `src/photsat/position_recovery.py`, `notebooks/08_representative_position_injection_recovery.ipynb` | `outputs/tables/module11_*`, `outputs/figures/module11/` | implemented |
| 12 | Baseline null BLS thresholds | `src/photsat/null_thresholds.py`, `notebooks/09_bls_null_thresholds.ipynb` | `outputs/tables/module12_*`, `outputs/figures/module12/` | implemented |
| 13 | NASA catalogue schema and canonical targets | `src/photsat/catalogue.py`, `notebooks/11_module13_nasa_catalogue_schema_inspection.ipynb` | `outputs/tables/module13/` | implemented |
| 14 | NASA-target windows and event sampling | `src/photsat/target_sampling.py`, `notebooks/12_module14_nasa_target_windows_event_sampling.ipynb` | `outputs/tables/module14/`, `outputs/figures/module14/` | implemented |
| 15 | NASA-target expected S/N screening | `src/photsat/target_snr.py`, `notebooks/13_module15_nasa_target_expected_snr_screening.ipynb` | `outputs/tables/module15/`, `outputs/figures/module15/` | implemented |
| 16 | Limited NASA priority-target BLS recovery | `src/photsat/target_recovery.py`, `notebooks/14_module16_nasa_priority_target_bls_recovery.ipynb` | `outputs/tables/module16/`, `outputs/figures/module16/` | implemented |
| 17 | Target-specific NASA null thresholds | `src/photsat/target_null_thresholds.py`, `notebooks/15_module17_nasa_priority_target_null_thresholds.ipynb` | `outputs/tables/module17/`, `outputs/figures/module17/` | implemented |

## Data Used

- `data/raw/pointing/2028.zip`: 12 monthly PhotSat pointing files.
- `data/raw/performance/Photsat_performances.pdf`: WIDE/RED/UV performance coefficients used by the noise model.
- `data/raw/docs/PhotSat_project.pdf`: project context and pointing-data description.
- `data/external/nasa_exoplanet_archive/`: cached NASA Exoplanet Archive tables used by Module 13.
- `outputs/`: generated tables, figures, experiment outputs, and reports.

## Key Outputs

Main output folders:

- `outputs/tables/`
- `outputs/figures/`
- `outputs/experiments/`
- `docs/`

Key CSV files:

- `outputs/tables/module10_representative_positions.csv`
- `outputs/tables/module11_representative_position_recovery_trials.csv`
- `outputs/tables/module12_null_bls_thresholds.csv`
- `outputs/tables/module13/module13_nasa_targets_period_1_90d.csv`
- `outputs/tables/module14/module14_nasa_target_sampling_summary.csv`
- `outputs/tables/module15/module15_nasa_target_expected_snr_summary.csv`
- `outputs/tables/module15/module15_nasa_snr_screening_priority_top25.csv`
- `outputs/tables/module16/module16_nasa_target_recovery_trials.csv`
- `outputs/tables/module17/module17_nasa_module16_recovery_with_null_flags.csv`

Verified NASA-target table sizes:

- Module 13 canonical NASA targets: 587 rows.
- Module 13 period 1-90 day subset: 540 rows.
- Module 14 target sampling summary: 540 rows.
- Module 15 priority tables: top 25 and top 100 exist.
- Module 16 priority recovery trials: 125 rows for 25 selected targets.
- Module 17 null BLS trials: 1250 rows.
- Module 17 q99-passing primary period-recovery rows: 14.

## Installation / Environment

Create and activate the conda environment:

```powershell
conda env create -f environment.yml
conda activate photsat
pip install -e .
```

Run the tests:

```powershell
python -m pytest
```

BLS-related code and tests require `astropy`. The environment file includes it; a different environment must install it separately.

## Reproducibility Notes

Generated outputs are already stored in `outputs/`. Notebooks should be run selectively and in order when an output needs to be regenerated. Do not re-download NASA data by default; use the cached files under `data/external/nasa_exoplanet_archive/` unless a refresh is part of the task.

Do not rerun every heavy notebook by default. Modules 16 and 17 run BLS grids for selected NASA targets and can take longer than the earlier diagnostic notebooks.

## Scientific Assumptions And Limits

- The FoV model is simplified: square FoV, fixed roll assumption, and simplified WIDE/RED detector layout.
- The light curves are synthetic, based on pointing windows and injected events.
- BLS period recovery is a diagnostic, not a confirmed detection.
- Expected S/N is a screening metric, not a detection claim.
- q95/q99 null thresholds are first-pass empirical thresholds, not final false-alarm probability calibration.
- NASA target recovery uses catalogue parameters and simulated PhotSat light curves, not real PhotSat observed fluxes.
- The current project does not claim all-sky completeness.
- Binary systems are represented through generic deeper/longer box-event simulations; there is not yet a dedicated real eclipsing-binary catalogue pipeline.
- There is no full 540-target BLS brute-force recovery.
- There is no full instrument, roll, overlap, or systematics model.

## Recommended Next Step

Prepare the final presentation and report using the existing Modules 1-17 outputs. Add a new science module only if the supervisor asks for one.
