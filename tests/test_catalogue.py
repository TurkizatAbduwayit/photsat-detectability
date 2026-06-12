import numpy as np
import pandas as pd

from photsat.catalogue import (
    add_target_quality_flags,
    build_select_columns,
    choose_nasa_source_table,
    hours_to_days,
    map_nasa_to_canonical_targets,
    missingness_report,
    transit_depth_percent_to_flux,
)


def test_transit_depth_percent_to_flux():
    values = pd.Series([1.0, 0.5, np.nan])
    result = transit_depth_percent_to_flux(values)

    assert result.iloc[0] == 0.01
    assert result.iloc[1] == 0.005
    assert np.isnan(result.iloc[2])


def test_hours_to_days():
    values = pd.Series([24.0, 12.0, np.nan])
    result = hours_to_days(values)

    assert result.iloc[0] == 1.0
    assert result.iloc[1] == 0.5
    assert np.isnan(result.iloc[2])


def test_map_nasa_to_canonical_targets_basic():
    raw = pd.DataFrame(
        {
            "pl_name": ["Planet b"],
            "hostname": ["Host"],
            "ra": [123.4],
            "dec": [-45.6],
            "sy_gaiamag": [10.5],
            "pl_orbper": [30.0],
            "pl_trandep": [1.2],
            "pl_trandur": [12.0],
            "pl_tranmid": [2459000.5],
            "discoverymethod": ["Transit"],
        }
    )

    mapped = map_nasa_to_canonical_targets(raw, source_table="pscomppars")

    assert mapped.loc[0, "ra_deg"] == 123.4
    assert mapped.loc[0, "dec_deg"] == -45.6
    assert mapped.loc[0, "gaia_g_mag"] == 10.5
    assert mapped.loc[0, "period_days"] == 30.0
    assert mapped.loc[0, "depth_flux"] == 0.012
    assert mapped.loc[0, "duration_days"] == 0.5
    assert mapped.loc[0, "target_id"] == "Planet b"


def test_quality_flags():
    canonical = pd.DataFrame(
        {
            "ra_deg": [10.0, 400.0, 20.0, 30.0],
            "dec_deg": [0.0, 0.0, -95.0, 10.0],
            "gaia_g_mag": [10.0, 10.0, 15.0, np.nan],
            "period_days": [30.0, 30.0, np.nan, 120.0],
            "duration_days": [0.5, 0.5, 0.5, 0.5],
            "depth_flux": [0.01, 0.01, -0.1, 0.01],
        }
    )

    flagged = add_target_quality_flags(canonical)

    assert flagged.loc[0, "valid_sky_position"]
    assert flagged.loc[0, "usable_for_next_window_step"]
    assert flagged.loc[0, "period_in_1_90d"]
    assert flagged.loc[0, "gaia_g_between_6_14"]

    assert not flagged.loc[1, "valid_sky_position"]
    assert not flagged.loc[1, "usable_for_next_window_step"]
    assert not flagged.loc[2, "has_period_days"]
    assert not flagged.loc[2, "depth_positive"]
    assert not flagged.loc[3, "gaia_g_between_6_14"]
    assert not flagged.loc[3, "period_in_1_90d"]


def test_missingness_report():
    frame = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [np.nan, np.nan, 1.0]})

    report = missingness_report(frame).set_index("column")

    assert report.loc["a", "n_missing"] == 1
    assert report.loc["a", "missing_fraction"] == 1 / 3
    assert report.loc["b", "n_missing"] == 2
    assert report.loc["b", "missing_fraction"] == 2 / 3


def test_build_select_columns():
    available = {"pl_name", "ra", "dec"}
    preferred = ["pl_name", "hostname", "ra", "dec", "pl_orbper"]

    assert build_select_columns(available, preferred) == ["pl_name", "ra", "dec"]


def test_choose_nasa_source_table_prefers_td_when_required_columns_present():
    tables = pd.DataFrame({"table_name": ["TD", "pscomppars"]})
    required = ["ra", "dec", "sy_gaiamag", "pl_orbper", "pl_trandep", "pl_trandur"]
    schemas = {
        "TD": pd.DataFrame({"column_name": required}),
        "pscomppars": pd.DataFrame({"column_name": ["ra", "dec"]}),
    }

    assert choose_nasa_source_table(tables, schemas, ["TD", "pscomppars"]) == "TD"


def test_choose_nasa_source_table_falls_back_to_pscomppars():
    tables = pd.DataFrame({"table_name": ["TD", "pscomppars"]})
    required = ["ra", "dec", "sy_gaiamag", "pl_orbper", "pl_trandep", "pl_trandur"]
    schemas = {
        "TD": pd.DataFrame({"column_name": ["ra", "dec"]}),
        "pscomppars": pd.DataFrame({"column_name": required}),
    }

    assert (
        choose_nasa_source_table(tables, schemas, ["TD", "pscomppars"])
        == "pscomppars"
    )
