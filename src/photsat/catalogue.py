"""Catalogue schema-inspection helpers for Module 13.

This module intentionally stops at catalogue schema inspection and canonical
target-table preparation. It does not compute PhotSat windows, simulate flux,
run BLS, or apply null-threshold detection.
"""

from __future__ import annotations

from collections.abc import Sequence
from io import StringIO
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import pandas as pd

NASA_TAP_SYNC_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"

PREFERRED_NASA_COLUMNS = [
    "pl_name",
    "hostname",
    "ra",
    "dec",
    "sy_gaiamag",
    "pl_orbper",
    "pl_tranmid",
    "pl_trandep",
    "pl_trandur",
    "tran_flag",
    "discoverymethod",
    "default_flag",
    "soltype",
    "pl_controv_flag",
    "ttv_flag",
    "pl_rade",
    "st_rad",
    "st_teff",
    "sy_vmag",
    "sy_kmag",
    "sy_tmag",
]

REQUIRED_MAPPING_COLUMNS = {
    "ra",
    "dec",
    "sy_gaiamag",
    "pl_orbper",
    "pl_trandep",
    "pl_trandur",
}

CANONICAL_TARGET_COLUMNS = [
    "target_id",
    "target_name",
    "host_name",
    "target_class",
    "source_catalogue",
    "source_table",
    "ra_deg",
    "dec_deg",
    "gaia_g_mag",
    "period_days",
    "epoch_raw_value",
    "epoch_raw_unit",
    "duration_days",
    "depth_flux",
    "raw_depth_value",
    "raw_depth_unit",
    "raw_duration_value",
    "raw_duration_unit",
    "discovery_method",
    "quality_flags",
    "mapping_notes",
]

QUALITY_FLAG_COLUMNS = [
    "valid_ra_deg",
    "valid_dec_deg",
    "valid_sky_position",
    "has_gaia_g_mag",
    "has_period_days",
    "has_duration_days",
    "has_depth_flux",
    "period_positive",
    "duration_positive",
    "depth_positive",
    "period_in_1_90d",
    "gaia_g_between_6_14",
    "usable_for_next_window_step",
]


def build_tap_url_or_params(adql: str, fmt: str = "csv") -> tuple[str, dict[str, str]]:
    """Return the NASA TAP sync URL and GET parameters for an ADQL query."""
    return NASA_TAP_SYNC_URL, {"query": str(adql), "format": str(fmt)}


def _download_with_requests(adql: str, timeout: int) -> str:
    import requests

    url, params = build_tap_url_or_params(adql, fmt="csv")
    response = requests.get(url, params=params, timeout=timeout)
    if response.status_code >= 400:
        raise RuntimeError(
            f"NASA TAP HTTP {response.status_code}: {response.text[:1000]}"
        )
    return response.text


def _download_with_urllib(adql: str, timeout: int) -> str:
    url, params = build_tap_url_or_params(adql, fmt="csv")
    full_url = f"{url}?{urlencode(params)}"
    try:
        with urlopen(full_url, timeout=timeout) as response:  # noqa: S310
            return response.read().decode("utf-8")
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"NASA TAP HTTP {exc.code}: {body[:1000]}") from exc
    except URLError as exc:
        raise RuntimeError(f"NASA TAP URL error: {exc}") from exc


def _parse_csv_text(text: str, source: str) -> pd.DataFrame:
    stripped = text.strip()
    if not stripped:
        raise RuntimeError(f"{source} returned an empty response.")
    if stripped.startswith("<"):
        raise RuntimeError(f"{source} returned non-CSV response: {stripped[:1000]}")
    try:
        return pd.read_csv(StringIO(text))
    except Exception as exc:  # noqa: BLE001 - convert to readable query failure.
        raise RuntimeError(f"Could not parse {source} CSV response: {exc}") from exc


def nasa_tap_query(
    adql: str,
    cache_path: Path | None = None,
    use_cache: bool = True,
    timeout: int = 120,
) -> pd.DataFrame:
    """Query NASA Exoplanet Archive TAP and return a dataframe.

    Successful live responses are saved to ``cache_path`` when provided. If
    ``use_cache`` is true and the cache exists, the cache is used explicitly and
    a message is printed so stale-cache use is visible to notebooks.
    """
    cache_path = Path(cache_path) if cache_path is not None else None
    if use_cache and cache_path is not None and cache_path.exists():
        print(f"Using cached NASA TAP result: {cache_path}")
        return pd.read_csv(cache_path)

    try:
        try:
            text = _download_with_requests(adql=adql, timeout=timeout)
        except ImportError:
            text = _download_with_urllib(adql=adql, timeout=timeout)
        frame = _parse_csv_text(text, "NASA TAP")
    except Exception:
        if use_cache and cache_path is not None and cache_path.exists():
            print(f"NASA TAP query failed; using cached result: {cache_path}")
            return pd.read_csv(cache_path)
        raise

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(text, encoding="utf-8")

    return frame


def query_nasa_tap(
    adql: str,
    cache_path: Path | None = None,
    use_cache: bool = True,
    timeout: int = 120,
) -> pd.DataFrame:
    """Alias for ``nasa_tap_query`` kept for notebook readability."""
    return nasa_tap_query(
        adql=adql,
        cache_path=cache_path,
        use_cache=use_cache,
        timeout=timeout,
    )


def read_cached_or_query(
    adql: str,
    cache_path: Path,
    use_cache: bool = True,
    timeout: int = 120,
) -> pd.DataFrame:
    """Read a cached NASA TAP CSV or run and cache the query."""
    return nasa_tap_query(
        adql=adql,
        cache_path=cache_path,
        use_cache=use_cache,
        timeout=timeout,
    )


def discover_nasa_tables(
    cache_path: Path | None = None,
    use_cache: bool = True,
    timeout: int = 120,
) -> pd.DataFrame:
    """Discover available NASA TAP tables."""
    adql = "SELECT schema_name, table_name FROM TAP_SCHEMA.tables"
    return nasa_tap_query(
        adql,
        cache_path=cache_path,
        use_cache=use_cache,
        timeout=timeout,
    )


def discover_nasa_tap_tables(
    cache_path: Path | None = None,
    use_cache: bool = True,
    timeout: int = 120,
) -> pd.DataFrame:
    """Alias for ``discover_nasa_tables``."""
    return discover_nasa_tables(
        cache_path=cache_path,
        use_cache=use_cache,
        timeout=timeout,
    )


def discover_nasa_columns(
    table_name: str,
    cache_path: Path | None = None,
    use_cache: bool = True,
    timeout: int = 120,
) -> pd.DataFrame:
    """Discover TAP_SCHEMA column metadata for one NASA TAP table."""
    safe_table_name = str(table_name).replace("'", "''")
    adql = f"SELECT * FROM TAP_SCHEMA.columns WHERE table_name = '{safe_table_name}'"
    return nasa_tap_query(
        adql,
        cache_path=cache_path,
        use_cache=use_cache,
        timeout=timeout,
    )


def discover_nasa_table_columns(
    table_name: str,
    cache_path: Path | None = None,
    use_cache: bool = True,
    timeout: int = 120,
) -> pd.DataFrame:
    """Alias for ``discover_nasa_columns``."""
    return discover_nasa_columns(
        table_name=table_name,
        cache_path=cache_path,
        use_cache=use_cache,
        timeout=timeout,
    )


def _column_names(columns_df: pd.DataFrame) -> set[str]:
    if columns_df is None or columns_df.empty or "column_name" not in columns_df:
        return set()
    return {str(value) for value in columns_df["column_name"].dropna()}


def _case_insensitive_lookup(values: Sequence[str]) -> dict[str, str]:
    return {str(value).lower(): str(value) for value in values}


def choose_nasa_source_table(
    tables_df: pd.DataFrame,
    schemas: dict[str, pd.DataFrame],
    preferred_tables: list[str],
) -> str:
    """Choose the best NASA source table from discovered tables and schemas."""
    if tables_df.empty or "table_name" not in tables_df.columns:
        raise ValueError("tables_df must contain a table_name column.")

    available_tables = [str(value) for value in tables_df["table_name"].dropna()]
    table_lookup = _case_insensitive_lookup(available_tables)

    for preferred in preferred_tables:
        actual_table = (
            preferred
            if preferred in available_tables
            else table_lookup.get(preferred.lower())
        )
        if actual_table is None:
            continue

        schema = schemas.get(actual_table)
        if schema is None:
            schema = schemas.get(preferred)
        if schema is None:
            schema = schemas.get(actual_table.lower())
        available_columns = {column.lower() for column in _column_names(schema)}
        if REQUIRED_MAPPING_COLUMNS.issubset(available_columns):
            return actual_table

    for preferred in preferred_tables:
        actual_table = (
            preferred
            if preferred in available_tables
            else table_lookup.get(preferred.lower())
        )
        if actual_table is not None:
            return actual_table

    raise ValueError("None of the preferred NASA source tables were found.")


def build_select_columns(
    available_columns: set[str],
    preferred_columns: list[str],
) -> list[str]:
    """Return preferred columns that are present in the available column set."""
    lookup = _case_insensitive_lookup(sorted(available_columns))
    selected = []
    for column in preferred_columns:
        actual = lookup.get(str(column).lower())
        if actual is not None:
            selected.append(actual)
    return selected


def build_nasa_transiting_planet_query(
    table_name: str,
    selected_columns: list[str],
    max_rows: int = 5000,
) -> str:
    """Build a conservative NASA TAP ADQL query for transiting planet rows."""
    if not selected_columns:
        raise ValueError("selected_columns must contain at least one column.")

    max_rows = int(max_rows)
    if max_rows <= 0:
        raise ValueError("max_rows must be positive.")

    columns = list(dict.fromkeys(str(column) for column in selected_columns))
    column_set = {column.lower() for column in columns}
    table_key = str(table_name).lower()

    where_terms = []
    for required in REQUIRED_MAPPING_COLUMNS:
        if required in column_set:
            actual = next(column for column in columns if column.lower() == required)
            where_terms.append(f"{actual} IS NOT NULL")

    if "tran_flag" in column_set:
        actual = next(column for column in columns if column.lower() == "tran_flag")
        where_terms.append(f"{actual} = 1")

    if "default_flag" in column_set and table_key in {"td", "ps"}:
        actual = next(column for column in columns if column.lower() == "default_flag")
        where_terms.append(f"{actual} = 1")

    if "soltype" in column_set and table_key == "ps":
        actual = next(column for column in columns if column.lower() == "soltype")
        where_terms.append(f"LOWER({actual}) LIKE '%conf%'")

    order_terms = []
    for column, direction in (
        ("sy_gaiamag", "ASC"),
        ("pl_trandep", "DESC"),
        ("pl_orbper", "ASC"),
    ):
        if column in column_set:
            actual = next(value for value in columns if value.lower() == column)
            order_terms.append(f"{actual} {direction}")

    query = f"SELECT TOP {max_rows} {', '.join(columns)} FROM {table_name}"
    if where_terms:
        query += " WHERE " + " AND ".join(where_terms)
    if order_terms:
        query += " ORDER BY " + ", ".join(order_terms)
    return query


def schema_summary_from_columns(columns_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize TAP_SCHEMA column metadata for one table."""
    if columns_df.empty:
        return pd.DataFrame(
            [
                {
                    "table_name": "",
                    "n_columns": 0,
                    "preferred_columns_found": "",
                    "required_mapping_columns_found": "",
                    "required_mapping_columns_missing": "|".join(
                        sorted(REQUIRED_MAPPING_COLUMNS)
                    ),
                }
            ]
        )

    table_name = (
        str(columns_df["table_name"].dropna().iloc[0])
        if "table_name" in columns_df and columns_df["table_name"].notna().any()
        else ""
    )
    available = _column_names(columns_df)
    available_lower = {column.lower() for column in available}
    preferred_found = build_select_columns(available, PREFERRED_NASA_COLUMNS)
    required_found = sorted(REQUIRED_MAPPING_COLUMNS & available_lower)
    required_missing = sorted(REQUIRED_MAPPING_COLUMNS - available_lower)

    return pd.DataFrame(
        [
            {
                "table_name": table_name,
                "n_columns": int(len(available)),
                "preferred_columns_found": "|".join(preferred_found),
                "required_mapping_columns_found": "|".join(required_found),
                "required_mapping_columns_missing": "|".join(required_missing),
            }
        ]
    )


def missingness_report(df: pd.DataFrame) -> pd.DataFrame:
    """Return missing-value counts and fractions for each dataframe column."""
    n_rows = int(len(df))
    rows = []
    for column in df.columns:
        n_missing = int(df[column].isna().sum())
        rows.append(
            {
                "column": str(column),
                "n_rows": n_rows,
                "n_missing": n_missing,
                "missing_fraction": n_missing / n_rows if n_rows else np.nan,
                "n_non_missing": int(n_rows - n_missing),
            }
        )
    return pd.DataFrame(rows)


def _numeric(value: Any) -> Any:
    return pd.to_numeric(value, errors="coerce")


def transit_depth_percent_to_flux(value: Any) -> Any:
    """Convert transit depth in percent to fractional flux depth."""
    return _numeric(value) / 100.0


def hours_to_days(value: Any) -> Any:
    """Convert hours to days."""
    return _numeric(value) / 24.0


def _series_or_nan(df: pd.DataFrame, column: str) -> pd.Series:
    if column in df.columns:
        return df[column]
    return pd.Series(np.nan, index=df.index)


def _text_series(df: pd.DataFrame, column: str) -> pd.Series:
    if column in df.columns:
        return df[column].fillna("").astype(str)
    return pd.Series("", index=df.index)


def _missing_columns(df: pd.DataFrame, columns: Sequence[str]) -> list[str]:
    return [column for column in columns if column not in df.columns]


def map_nasa_to_canonical_targets(
    df: pd.DataFrame,
    source_table: str,
) -> pd.DataFrame:
    """Map a NASA Exoplanet Archive table to the Module 13 canonical schema."""
    output = pd.DataFrame(index=df.index)

    pl_name = _text_series(df, "pl_name")
    hostname = _text_series(df, "hostname")
    fallback_ids = [
        f"{host or 'target'}_{index}" for index, host in zip(df.index, hostname, strict=True)
    ]
    target_id = pl_name.where(pl_name.str.strip() != "", fallback_ids)

    output["target_id"] = target_id
    output["target_name"] = pl_name.replace("", np.nan)
    output["host_name"] = hostname.replace("", np.nan)
    output["target_class"] = "confirmed_transiting_exoplanet"
    output["source_catalogue"] = "NASA Exoplanet Archive"
    output["source_table"] = str(source_table)
    output["ra_deg"] = _numeric(_series_or_nan(df, "ra"))
    output["dec_deg"] = _numeric(_series_or_nan(df, "dec"))
    output["gaia_g_mag"] = _numeric(_series_or_nan(df, "sy_gaiamag"))
    output["period_days"] = _numeric(_series_or_nan(df, "pl_orbper"))
    output["epoch_raw_value"] = _numeric(_series_or_nan(df, "pl_tranmid"))
    output["epoch_raw_unit"] = (
        "days; archive time system from catalogue column metadata"
        if "pl_tranmid" in df.columns
        else ""
    )
    output["duration_days"] = hours_to_days(_series_or_nan(df, "pl_trandur"))
    output["depth_flux"] = transit_depth_percent_to_flux(
        _series_or_nan(df, "pl_trandep")
    )
    output["raw_depth_value"] = _numeric(_series_or_nan(df, "pl_trandep"))
    output["raw_depth_unit"] = "percent" if "pl_trandep" in df.columns else ""
    output["raw_duration_value"] = _numeric(_series_or_nan(df, "pl_trandur"))
    output["raw_duration_unit"] = "hours" if "pl_trandur" in df.columns else ""
    output["discovery_method"] = _text_series(df, "discoverymethod").replace("", np.nan)
    output["quality_flags"] = ""

    missing = _missing_columns(
        df,
        [
            "pl_name",
            "hostname",
            "ra",
            "dec",
            "sy_gaiamag",
            "pl_orbper",
            "pl_tranmid",
            "pl_trandep",
            "pl_trandur",
            "discoverymethod",
        ],
    )
    notes = [f"mapped from NASA {source_table}"]
    if missing:
        notes.append("missing catalogue columns: " + "|".join(missing))
    if "pl_tranmid" in df.columns:
        notes.append("Module 14 must handle ephemeris/time-system alignment")
    output["mapping_notes"] = "; ".join(notes)

    return output.loc[:, CANONICAL_TARGET_COLUMNS].reset_index(drop=True)


def add_target_quality_flags(canonical_df: pd.DataFrame) -> pd.DataFrame:
    """Add quality-flag booleans and a pipe-separated flag string."""
    output = canonical_df.copy()

    ra = _numeric(output.get("ra_deg", np.nan))
    dec = _numeric(output.get("dec_deg", np.nan))
    gaia_g = _numeric(output.get("gaia_g_mag", np.nan))
    period = _numeric(output.get("period_days", np.nan))
    duration = _numeric(output.get("duration_days", np.nan))
    depth = _numeric(output.get("depth_flux", np.nan))

    output["valid_ra_deg"] = np.isfinite(ra) & (ra >= 0.0) & (ra < 360.0)
    output["valid_dec_deg"] = np.isfinite(dec) & (dec >= -90.0) & (dec <= 90.0)
    output["valid_sky_position"] = output["valid_ra_deg"] & output["valid_dec_deg"]
    output["has_gaia_g_mag"] = np.isfinite(gaia_g)
    output["has_period_days"] = np.isfinite(period)
    output["has_duration_days"] = np.isfinite(duration)
    output["has_depth_flux"] = np.isfinite(depth)
    output["period_positive"] = output["has_period_days"] & (period > 0.0)
    output["duration_positive"] = output["has_duration_days"] & (duration > 0.0)
    output["depth_positive"] = output["has_depth_flux"] & (depth > 0.0)
    output["period_in_1_90d"] = (
        output["period_positive"] & (period >= 1.0) & (period <= 90.0)
    )
    output["gaia_g_between_6_14"] = (
        output["has_gaia_g_mag"] & (gaia_g >= 6.0) & (gaia_g <= 14.0)
    )
    output["usable_for_next_window_step"] = (
        output["valid_sky_position"]
        & output["has_gaia_g_mag"]
        & output["has_period_days"]
        & output["has_duration_days"]
        & output["has_depth_flux"]
        & output["period_positive"]
        & output["duration_positive"]
        & output["depth_positive"]
    )

    def join_flags(row: pd.Series) -> str:
        return "|".join(flag for flag in QUALITY_FLAG_COLUMNS if bool(row[flag]))

    output["quality_flags"] = output.apply(join_flags, axis=1)

    return output


def summarize_quality_flags(canonical_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize quality flag counts and fractions."""
    n_rows = int(len(canonical_df))
    rows = []
    for flag in QUALITY_FLAG_COLUMNS:
        if flag in canonical_df.columns:
            n_true = int(canonical_df[flag].fillna(False).astype(bool).sum())
        else:
            n_true = 0
        rows.append(
            {
                "quality_flag": flag,
                "n_rows": n_rows,
                "n_true": n_true,
                "fraction_true": n_true / n_rows if n_rows else np.nan,
            }
        )
    return pd.DataFrame(rows)


def write_query_error_report(errors: list[str], path: Path) -> None:
    """Write readable NASA TAP query errors to disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if errors:
        text = "\n\n".join(str(error) for error in errors)
    else:
        text = "No query errors recorded."
    path.write_text(text + "\n", encoding="utf-8")


__all__ = [
    "CANONICAL_TARGET_COLUMNS",
    "NASA_TAP_SYNC_URL",
    "PREFERRED_NASA_COLUMNS",
    "QUALITY_FLAG_COLUMNS",
    "REQUIRED_MAPPING_COLUMNS",
    "add_target_quality_flags",
    "build_nasa_transiting_planet_query",
    "build_select_columns",
    "build_tap_url_or_params",
    "choose_nasa_source_table",
    "discover_nasa_columns",
    "discover_nasa_table_columns",
    "discover_nasa_tables",
    "discover_nasa_tap_tables",
    "hours_to_days",
    "map_nasa_to_canonical_targets",
    "missingness_report",
    "nasa_tap_query",
    "query_nasa_tap",
    "read_cached_or_query",
    "schema_summary_from_columns",
    "summarize_quality_flags",
    "transit_depth_percent_to_flux",
    "write_query_error_report",
]
