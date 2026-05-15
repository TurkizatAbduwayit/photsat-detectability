# PhotSat Detectability

## Aim

This project estimates when PhotSat observes a target and whether a periodic transit or eclipse signal can be recovered. The current code uses the 2028 pointing files, a simplified `PhotSatFOV` detector model, WIDE/RED noise, synthetic box-shaped events, BLS, and a small sky-position sample.

The notebooks now include a 73-position sky sample, a limited injection-recovery run on selected representative positions, and first-pass null BLS thresholds. They do not yet use real catalogues or all-sky injection recovery.

## Data

- `data/raw/pointing/2028.zip`: 12 monthly pointing CSV files.
- Pointing rows are expected to provide `Timestamp`, `RA_deg`, and `Dec_deg`.
- `PhotSat_project.pdf`: project context, 2028 pointing files, target observability, light-curve simulations, BLS as the first detection/recovery method, and the 50-observation onboard coadd.
- `Photsat_performances.pdf`: photometric error relation and WIDE/RED/UV coefficients from Table 6.
- `photsat_sequence.pdf`: simplified detector layout and the square PhotSat FoV model used here.

## Workflow

```text
2028 pointing files
  -> target observation windows
  -> event sampling
  -> WIDE/RED noise
  -> synthetic light curve
  -> BLS recovery
  -> injection-recovery grid
  -> sky-position sampling
  -> representative-position injection recovery
  -> null BLS thresholds
```

## Main assumptions

- `PhotSatFOV` is an ideal 8 deg x 8 deg square.
- Detector sectors use a 2 x 2 WIDE/RED checkerboard:
  - top-left: WIDE
  - top-right: RED
  - bottom-left: RED
  - bottom-right: WIDE
- `roll_angle_deg=0.0` because the 2028 pointing files do not include roll angle.
- Sector-boundary observations are excluded from the science window.
- The science light-curve workflow uses WIDE and RED only.
- Modules 7, 8, and 9 should not silently accept `BOUNDARY` or `OUT` rows.
- Photometric noise follows `log sigma = a + b * magnitude`, with exposure-time and number-of-observations scaling.
- The default noise setup uses the 50-observation coadd.
- Events are box-shaped.
- BLS is the current recovery method.

## Repository layout

- `data/raw/pointing/`: PhotSat pointing data, including `2028.zip`.
- `notebooks/`: notebooks 01-09 for the current analysis.
- `src/photsat/`: reusable code.
- `tests/`: unit tests for the `src/photsat` modules.
- `outputs/tables/`: generated tables from Modules 4-9.
- `outputs/figures/`: generated figures from Modules 4-9.
- `paper/`: notes and manuscript outline.

Source modules:

- `src/photsat/coordinates.py`
- `src/photsat/io.py`
- `src/photsat/fov.py`
- `src/photsat/window.py`
- `src/photsat/events.py`
- `src/photsat/noise.py`
- `src/photsat/lightcurve.py`
- `src/photsat/recovery.py`
- `src/photsat/injection_recovery.py`
- `src/photsat/sky_sampling.py`
- `src/photsat/position_recovery.py`
- `src/photsat/null_thresholds.py`

Test modules include the matching files under `tests/`, including `tests/test_sky_sampling.py`, `tests/test_position_recovery.py`, and `tests/test_null_thresholds.py`.

## Notebooks

| Notebook | What it does |
| --- | --- |
| `01_observation_window_single_target.ipynb` | Computes the `PhotSatFOV` observation window for one sanity-check target. |
| `02_periodic_event_catch_probability_single_target.ipynb` | Counts how often periodic events are sampled by that window. |
| `03_photsat_noise_model.ipynb` | Applies the WIDE/RED PhotSat noise model. |
| `04_synthetic_light_curve_injection_single_target.ipynb` | Injects a box-shaped event and adds band-aware noise. |
| `05_bls_recovery_single_target.ipynb` | Runs BLS on the synthetic light curve. |
| `06_injection_recovery_grid_single_target.ipynb` | Runs the controlled single-target injection-recovery grid. |
| `07_sky_position_sampling.ipynb` | Samples 73 sky positions and compares observation windows and event catch statistics. |
| `08_representative_position_injection_recovery.ipynb` | Runs a limited injection-recovery grid on representative sky positions. |
| `09_bls_null_thresholds.ipynb` | Runs depth-zero null BLS trials and applies empirical thresholds to Module 11 results. |

## Setup

```powershell
conda activate photsat
cd E:\research\photsat-detectability
python -m pip install -e .
```

If the Jupyter kernel is missing:

```powershell
python -m ipykernel install --user --name photsat --display-name "Python (photsat)"
```

## Checks

```powershell
python -m pytest
python -m ruff check src tests
python -m black --check src tests
```

## Notebook execution

Example for notebook 01:

```powershell
jupyter nbconvert `
  --to notebook `
  --execute notebooks/01_observation_window_single_target.ipynb `
  --output-dir results/notebook-checks `
  --ExecutePreprocessor.timeout=900
```

Example for notebook 06:

```powershell
jupyter nbconvert `
  --to notebook `
  --execute notebooks/06_injection_recovery_grid_single_target.ipynb `
  --output-dir results/notebook-checks `
  --ExecutePreprocessor.timeout=1800
```

Example for notebook 07:

```powershell
jupyter nbconvert `
  --to notebook `
  --execute notebooks/07_sky_position_sampling.ipynb `
  --output-dir results/notebook-checks `
  --ExecutePreprocessor.timeout=1800
```

Example for notebook 08:

```powershell
jupyter nbconvert `
  --to notebook `
  --execute notebooks/08_representative_position_injection_recovery.ipynb `
  --output-dir results/notebook-checks `
  --ExecutePreprocessor.timeout=2400
```

Example for notebook 09:

```powershell
jupyter nbconvert `
  --to notebook `
  --execute notebooks/09_bls_null_thresholds.ipynb `
  --output-dir results/notebook-checks `
  --ExecutePreprocessor.timeout=3000
```

## Outputs

- Module 4: observation-window tables and figures in `outputs/tables/` and `outputs/figures/module4/`.
- Module 5: event-sampling tables and figures in `outputs/tables/` and `outputs/figures/module5/`.
- Module 6: noise-model tables and figures in `outputs/tables/` and `outputs/figures/module6/`.
- Module 7: synthetic-light-curve tables and figures in `outputs/tables/` and `outputs/figures/module7/`.
- Module 8: BLS recovery tables and figures in `outputs/tables/` and `outputs/figures/module8/`.
- Module 9: injection-recovery tables and figures in `outputs/tables/` and `outputs/figures/module9/`.
- Module 10: sky-position sampling tables and figures in `outputs/tables/` and `outputs/figures/module10/`.
- Module 11: representative-position recovery tables and figures in `outputs/tables/` and `outputs/figures/module11/`.
- Module 12: null BLS threshold tables and figures in `outputs/tables/` and `outputs/figures/module12/`.

Module 9 tables:

- `outputs/tables/module9_single_target_injection_recovery_trials.csv`
- `outputs/tables/module9_single_target_recovery_summary_grid.csv`
- `outputs/tables/module9_single_target_depth50_thresholds.csv`
- `outputs/tables/module9_single_target_depth90_thresholds.csv`

Module 9 figures:

- `outputs/figures/module9/recovery_fraction_depth_period.png`
- `outputs/figures/module9/recovery_fraction_depth_magnitude.png`
- `outputs/figures/module9/expected_snr_depth_period.png`
- `outputs/figures/module9/recovery_fraction_vs_expected_snr.png`

Module 10 tables:

- `outputs/tables/module10_sky_position_grid.csv`
- `outputs/tables/module10_sky_position_window_summary.csv`
- `outputs/tables/module10_sky_position_event_sampling_epoch_grid.csv`
- `outputs/tables/module10_sky_position_event_sampling_summary.csv`
- `outputs/tables/module10_representative_positions.csv`

Module 10 figures:

- `outputs/figures/module10/sky_position_n_observations.png`
- `outputs/figures/module10/sky_position_wide_fraction.png`
- `outputs/figures/module10/sky_position_max_gap_days.png`
- `outputs/figures/module10/sky_position_event_catch_p30d_d6h.png`
- `outputs/figures/module10/representative_positions.png`
- `outputs/figures/module10/representative_position_windows.png`

Module 11 tables:

- `outputs/tables/module11_representative_position_window_summary_used.csv`
- `outputs/tables/module11_representative_position_trial_grid.csv`
- `outputs/tables/module11_representative_position_recovery_trials.csv`
- `outputs/tables/module11_representative_position_recovery_summary.csv`
- `outputs/tables/module11_representative_position_level_summary.csv`
- `outputs/tables/module11_representative_position_depth50_thresholds.csv`
- `outputs/tables/module11_representative_position_depth90_thresholds.csv`

Module 11 figures:

- `outputs/figures/module11/overall_recovery_fraction_by_position.png`
- `outputs/figures/module11/recovery_fraction_position_period.png`
- `outputs/figures/module11/recovery_fraction_position_depth.png`
- `outputs/figures/module11/recovery_fraction_vs_expected_snr_by_position.png`
- `outputs/figures/module11/coverage_vs_recovery_fraction.png`
- `outputs/figures/module11/max_gap_vs_recovery_fraction.png`

Module 12 tables:

- `outputs/tables/module12_representative_position_window_summary_used.csv`
- `outputs/tables/module12_null_trial_grid.csv`
- `outputs/tables/module12_null_bls_trials.csv`
- `outputs/tables/module12_null_bls_thresholds.csv`
- `outputs/tables/module12_representative_position_recovery_with_null_flags.csv`
- `outputs/tables/module12_detection_summary_with_null_thresholds.csv`
- `outputs/tables/module12_position_level_detection_summary.csv`
- `outputs/tables/module12_depth50_thresholds_with_null_detection.csv`
- `outputs/tables/module12_depth90_thresholds_with_null_detection.csv`

Module 12 figures:

- `outputs/figures/module12/null_best_power_sde_distribution.png`
- `outputs/figures/module12/null_best_depth_snr_distribution.png`
- `outputs/figures/module12/null_sde_q99_by_position.png`
- `outputs/figures/module12/recovery_sde_vs_null_threshold.png`
- `outputs/figures/module12/detection_fraction_position_period_with_null_threshold.png`
- `outputs/figures/module12/detection_fraction_position_depth_with_null_threshold.png`
- `outputs/figures/module12/period_recovery_vs_null_threshold_detection.png`

## Scope

Included now:

- one-target observation windows
- WIDE/RED noise
- box-event injection
- BLS recovery
- controlled injection-recovery grid for one target and one observation window
- sky-position sampling with 72 grid positions plus `sanity_row0`
- representative-position injection recovery
- empirical null BLS thresholds
- null-threshold detection flags applied to representative-position injection recovery

Not included yet:

- real catalogue ingestion
- all-sky brute-force recovery
- final high-precision false-alarm calibration
- realistic transit model with limb darkening
- exposure-overlap model
- roll-angle update
