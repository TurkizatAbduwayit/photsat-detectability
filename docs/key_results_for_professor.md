# PhotSat Detectability: Key Results for Discussion

## Current Implementation

The project now has Modules 1-17 implemented. Modules 1-12 are the baseline synthetic workflow: pointing I/O, simplified PhotSatFOV windows, event sampling, WIDE/RED noise, synthetic light-curve injection, BLS recovery, injection-recovery grids, sky-position sampling, representative-position recovery, and first-pass null BLS thresholds.

Modules 13-17 add a NASA Exoplanet Archive real-target diagnostic workflow: catalogue schema mapping, target windows and event sampling, expected S/N screening, limited BLS recovery for top-priority targets, and target-specific no-signal null thresholds.

## Baseline Results

- Module 4 sanity target observations: 963.
- Module 10 sky positions sampled: 73.
- Module 10 representative positions selected: 5.
- Module 11 representative-position period-recovery fraction: 0.033.
- Module 12 null-threshold detection fraction for the baseline representative-position run: 0.0.

## NASA Target Results

- Module 13 canonical NASA targets: 587 rows.
- Module 13 period 1-90 day subset: 540 rows.
- Module 14 target sampling summary: 540 targets.
- Module 15 S/N-priority tables exist for top 25 and top 100 targets.
- Module 16 BLS recovery: 125 trials for 25 priority targets; 30 primary period-recovered rows.
- Module 17 null BLS trials: 1250 rows.
- Module 17 q99-passing primary period-recovery rows: 14.
- Module 17 q99-thresholded targets with at least one primary recovery: KELT-20 b, KELT-9 b, HD 202772 A b, and AU Mic b.

## Supplemental Tests

- Module 5b compares Monte Carlo event catch for 1 h, 6 h, and 12 h durations.
- Module 11b tests brighter, deeper, longer-duration events at representative positions.
- Module 12b applies null thresholds to that bright/deep/duration sweep.
- Module 11c isolates recovery versus Gaia G magnitude for one fixed high-signal setup.

## Interpretation

The current results show that PhotSat sampling geometry, event phase, duration, brightness, depth, and BLS alias structure all matter. Expected S/N is useful for ranking targets, but high expected S/N does not guarantee period recovery. Target-specific null thresholds remove some Module 16 period recoveries, so the Module 17 q99-passing rows should be treated as diagnostics for inspection, not final detections.

## Caveats To Keep Visible

- No confirmed PhotSat detections.
- No real PhotSat observed light curves.
- No final false-alarm probability calibration.
- No all-sky completeness claim.
- No full 540-target BLS brute-force recovery.
- No dedicated real eclipsing-binary catalogue pipeline.
- No full instrument, roll, overlap, or systematics model.

## Proposed Next Stage

Prepare the final presentation/report from the existing Modules 1-17 outputs. Add a new science module only if the supervisor requests one.
