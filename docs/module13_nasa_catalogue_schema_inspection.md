# Module 13 - NASA Exoplanet Archive Catalogue Schema Inspection

## Purpose

Module 13 starts the real target-data stage by inspecting catalogue schemas and preparing canonical candidate preview tables. It does not perform PhotSat detection, and it only performs schema inspection, column mapping, missingness reporting, and preview-table creation.

## Data Source

- Source: NASA Exoplanet Archive TAP.
- Primary table selected: TD.
- Query time: 2026-05-28T13:35:53+00:00.
- Raw rows retrieved: 587.
- Query status: success_or_cache.

## Schema Discovery

- Candidate tables checked: TD, td, pscomppars, ps.
- Preferred columns found in raw table: pl_name, ra, dec, sy_gaiamag, pl_orbper, pl_tranmid, pl_trandep, pl_trandur, default_flag, ttv_flag, pl_rade, st_rad, st_teff, sy_vmag, sy_kmag, sy_tmag.
- Preferred columns missing from raw table: hostname, tran_flag, discoverymethod, soltype, pl_controv_flag.

## Column Mapping

| catalogue_column | canonical_column | unit_conversion | notes |
| --- | --- | --- | --- |
| pl_name | target_id/target_name | none | target_id uses pl_name when available |
| hostname | host_name | none | host star name |
| ra | ra_deg | none | decimal degrees |
| dec | dec_deg | none | decimal degrees |
| sy_gaiamag | gaia_g_mag | none | Gaia G magnitude |
| pl_orbper | period_days | none | days |
| pl_tranmid | epoch_raw_value | none | raw archive epoch; time system alignment deferred to Module 14 |
| pl_trandur | duration_days | hours / 24 | archive transit duration is treated as hours |
| pl_trandep | depth_flux | percent / 100 | archive transit depth is treated as percent |
| discoverymethod | discovery_method | none | metadata only |

## Unit Conversions

- duration_days = pl_trandur / 24
- depth_flux = pl_trandep / 100
- period_days = pl_orbper
- Gaia G magnitude = sy_gaiamag
- RA/Dec are decimal degrees from ra/dec
- epoch is stored raw; Module 14 must handle ephemeris/time-system alignment

## Candidate Preview

- Raw rows: 587
- Mapped canonical rows: 587
- Complete required-field rows: 587
- Period 1-90 d rows: 540
- Top-25 preview path: outputs/tables/module13/module13_nasa_candidate_preview_top25.csv

## Limitations

- No PhotSatFOV windows were computed.
- No event catch calculation was run.
- No noise model was run.
- No BLS recovery was run.
- No null threshold was applied.
- No final detectability or all-sky completeness is claimed.
- Catalogue parameters may come from heterogeneous literature sources.
- Ephemeris time systems need careful handling later.

## Pipeline Continuation

Module 14 now computes PhotSatFOV windows and event sampling for the NASA target subset. See `docs/module14_nasa_target_windows_event_sampling.md` and the README for the current full pipeline.
