# bright_g_depth10_duration_sweep

This is a parameter sensitivity experiment, not a formal pipeline replacement.

- Gaia G magnitude uses the astronomical convention: smaller G magnitude values are brighter.
- duration = 0.25 d is already 6 hours.
- This experiment keeps 0.25 d as the baseline and adds 0.5 d = 12 hours.
- Module 10 does not use G magnitude or depth; it only tests event sampling duration dependence.
- Module 11 uses brighter G values, deeper depth, and the duration sweep.
- Module 12 uses the same G values as Module 11 for null thresholds.
- All results are written under this experiment directory and do not overwrite baseline Module 10/11/12 outputs.
- Results are representative-position diagnostics, not catalogue-level or all-sky final detectability.
- q95/q99 empirical null thresholds are not final false-alarm-probability calibration.
