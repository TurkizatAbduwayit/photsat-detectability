# PhotSat Detectability

This repository contains code and notebooks for assessing the capability of the PhotSat mission to detect and characterize transiting exoplanets and eclipsing binary systems.

## Project goals

1. Read PhotSat 2028 pointing files.
2. Compute observation timestamps for a target star with the active PhotSat
   8 deg x 8 deg square FoV model.
3. Build a PhotSat photometric performance / noise model.
4. Simulate exoplanet transit and eclipsing-binary light curves.
5. Run detection methods such as Box-Least-Squares.
6. Perform injection-recovery experiments to estimate detectability.

## Active FoV model

The active pipeline uses a PhotSat-only FoV model: an ideal 8 deg x 8 deg
square footprint split into four WIDE/RED quadrants. The pointing files provide
RA/Dec centers but no detector roll angle, so the current default is
`roll_angle_deg=0.0`.

Exact hits on WIDE/RED sector boundaries are treated conservatively by default:
`boundary_policy="exclude"` labels them as `BOUNDARY` and removes them from the
selected science window. Alternative policies are available in `PhotSatFOV` for
diagnostic comparisons.

## Repository structure

- `data/raw/`: raw PhotSat data files, not tracked by git
- `data/processed/`: processed intermediate data, not tracked by git
- `data/external/`: external catalog data, not tracked by git
- `notebooks/`: exploratory analysis notebooks
- `src/photsat/`: reusable Python package
- `tests/`: unit tests
- `outputs/`: regenerated figures and tables used by the notebooks
- `results/`: scratch/generated logs and optional intermediate results
- `paper/`: paper outline, notes, and references

## Python environment

The main environment is called `photsat`.

It is based on Python 3.11 and uses packages such as numpy, scipy, pandas, astropy, matplotlib, jupyterlab, and batman-package.

### Module 8 — BLS recovery

Module 8 runs Box Least Squares recovery on the Module 7 synthetic noisy PhotSat light curve. It reports the best BLS period, duration, transit time, depth, power, an SDE-like normalized power, and whether the injected period is recovered within a specified tolerance.

Canonical notebook:

- `notebooks/05_bls_recovery_single_target.ipynb`

Main outputs:

- `outputs/tables/module8_bls_periodogram_single_target.csv`
- `outputs/tables/module8_bls_recovery_summary.csv`
- `outputs/tables/module8_bls_top_candidates.csv`
- `outputs/tables/module8_light_curve_with_bls_model.csv`
- `outputs/figures/module8/`