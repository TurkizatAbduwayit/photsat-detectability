# PhotSat Detectability

This repository contains code and notebooks for assessing the capability of the PhotSat mission to detect and characterize transiting exoplanets and eclipsing binary systems.

## Project goals

1. Read PhotSat 2028 pointing files.
2. Compute observation timestamps for a target star given its RA and Dec.
3. Build a PhotSat photometric performance / noise model.
4. Simulate exoplanet transit and eclipsing-binary light curves.
5. Run detection methods such as Box-Least-Squares.
6. Perform injection-recovery experiments to estimate detectability.

## Repository structure

- `data/raw/`: raw PhotSat data files, not tracked by git
- `data/processed/`: processed intermediate data, not tracked by git
- `data/external/`: external catalog data, not tracked by git
- `notebooks/`: exploratory analysis notebooks
- `src/photsat/`: reusable Python package
- `tests/`: unit tests
- `results/`: generated figures, tables, and logs
- `paper/`: paper outline, notes, and references

## Python environment

The main environment is called `photsat`.

It is based on Python 3.11 and uses packages such as numpy, scipy, pandas, astropy, matplotlib, jupyterlab, and batman-package.
