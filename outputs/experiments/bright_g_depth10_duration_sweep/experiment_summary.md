# bright_g_depth10_duration_sweep summary

## Parameters tested

- Gaia G magnitudes: [6.0, 8.0, 10.0, 12.0]. G=6 and G=8 are brighter than G=10 and G=12.
- Depth values: [0.03, 0.1]. depth=0.10 is a 10% flux drop.
- Duration values: [0.25, 0.5]. 0.25 d is 6 h and 0.5 d is 12 h.
- Period values: [10.0, 30.0, 60.0].
- Null seeds: 1 through 20.

## Scope

- Module 10 only changes event-duration sampling and does not use G magnitude or depth.
- Module 11 is period-recovery injection-recovery at representative positions.
- Module 12 is stricter null-threshold detection using q99 null SDE and q99 null depth-S/N.
- Results are representative-position diagnostics, not catalogue-level or all-sky results.
- q95/q99 empirical thresholds are not final FAP calibration.

## Compact metrics

- Representative positions: 5
- Module 10 event-sampling rows: 4380
- Module 11 trials: 480
- Module 11 period-recovered trials: 108
- Module 11 overall period-recovery fraction: 0.225000
- Module 12 null trials: 400
- Module 12 detected with q99 null threshold: 3
- Module 12 overall detection fraction with q99 null threshold: 0.006250
