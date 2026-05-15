"""Utilities for reading PhotSat pointing data.

This module reads the yearly pointing ZIP file and converts the monthly
CSV files into one normalized dataframe. The output is used by the FoV
and observation-window modules.
"""

from __future__ import annotations

import re
import zipfile
from pathlib import Path

import pandas as pd

POINTING_REQUIRED_COLUMNS = ("Timestamp", "RA_deg", "Dec_deg")
POINTING_OUTPUT_COLUMNS = (
    "timestamp",
    "ra_deg",
    "dec_deg",
    "year",
    "month",
    "source_file",
)

_POINTING_FILENAME_RE = re.compile(r"(?P<year>\d{4})(?P<month>\d{2})\.csv$")

"""List the filenames in the zip file, which can be filtered by suffix."""
def list_zip_files(zip_path: str | Path, suffix: str | None = None) -> list[str]:
    """Return sorted file names contained in a ZIP archive.

    Parameters
    ----------
    zip_path
        Path to the ZIP archive.
    suffix
        Optional filename suffix filter, for example ".csv".

    Returns
    -------
    list of str
        Sorted file names inside the ZIP archive.
    """
    zip_path = Path(zip_path)

    if not zip_path.exists():
        raise FileNotFoundError(f"ZIP file does not exist: {zip_path}")

    with zipfile.ZipFile(zip_path) as archive:
        files = [name for name in archive.namelist() if not name.endswith("/")]

    if suffix is not None:
        files = [name for name in files if name.lower().endswith(suffix.lower())]

    return sorted(files)


def _extract_year_month_from_pointing_name(member_name: str) -> tuple[int, int]:
    """Extract year and month from a pointing CSV filename."""
    filename = Path(member_name).name
    match = _POINTING_FILENAME_RE.fullmatch(filename)

    if match is None:
        raise ValueError(
            "Pointing CSV filename must look like YYYYMM.csv, "
            f"but got: {member_name}"
        )

    year = int(match.group("year"))
    month = int(match.group("month"))

    if not 1 <= month <= 12:
        raise ValueError(f"Invalid month in pointing filename: {member_name}")

    return year, month


def _validate_pointing_dataframe(df: pd.DataFrame, source: str) -> None:
    """Validate a normalized pointing dataframe."""
    missing_values = df[["timestamp", "ra_deg", "dec_deg"]].isna().any()

    if missing_values.any():
        bad_columns = list(missing_values[missing_values].index)
        raise ValueError(
            f"Missing or invalid values in {source}; affected columns: {bad_columns}"
        )

    if not df["ra_deg"].between(0.0, 360.0, inclusive="left").all():
        raise ValueError(f"RA values must satisfy 0 <= RA < 360 deg in {source}")

    if not df["dec_deg"].between(-90.0, 90.0, inclusive="both").all():
        raise ValueError(f"Dec values must satisfy -90 <= Dec <= 90 deg in {source}")


def read_pointing_zip(zip_path: str | Path) -> pd.DataFrame:
    """Read a PhotSat yearly pointing ZIP file into a single dataframe.

    Parameters
    ----------
    zip_path
        Path to a ZIP archive containing monthly PhotSat pointing CSV files.

    Returns
    -------
    pandas.DataFrame
        A dataframe with columns:

        - ``timestamp``: pandas datetime64 timestamp
        - ``ra_deg``: pointing right ascension in degrees
        - ``dec_deg``: pointing declination in degrees
        - ``year``: year inferred from the CSV filename
        - ``month``: month inferred from the CSV filename
        - ``source_file``: original ZIP member name

    Notes
    -----
    For the 2028 PhotSat pointing files, the input CSV columns are expected to be
    ``Timestamp``, ``RA_deg``, and ``Dec_deg``.
    """
    zip_path = Path(zip_path)

    if not zip_path.exists():
        raise FileNotFoundError(f"Pointing ZIP file does not exist: {zip_path}")

    frames: list[pd.DataFrame] = []

    with zipfile.ZipFile(zip_path) as archive:
        csv_members = sorted(
            name
            for name in archive.namelist()
            if name.lower().endswith(".csv") and not name.endswith("/")
        )

        if not csv_members:
            raise ValueError(f"No CSV files found in pointing ZIP: {zip_path}")

        for member_name in csv_members:
            year, month = _extract_year_month_from_pointing_name(member_name)

            with archive.open(member_name) as file_obj:
                raw = pd.read_csv(file_obj)

            missing_columns = [
                column
                for column in POINTING_REQUIRED_COLUMNS
                if column not in raw.columns
            ]

            if missing_columns:
                raise ValueError(
                    f"Missing required columns in {member_name}: {missing_columns}"
                )

            frame = pd.DataFrame(
                {
                    "timestamp": pd.to_datetime(raw["Timestamp"], errors="coerce"),
                    "ra_deg": pd.to_numeric(raw["RA_deg"], errors="coerce"),
                    "dec_deg": pd.to_numeric(raw["Dec_deg"], errors="coerce"),
                    "year": year,
                    "month": month,
                    "source_file": member_name,
                }
            )

            _validate_pointing_dataframe(frame, member_name)
            frames.append(frame)

    pointing = pd.concat(frames, ignore_index=True)
    pointing = pointing.sort_values("timestamp").reset_index(drop=True)

    return pointing.loc[:, POINTING_OUTPUT_COLUMNS]


def summarize_pointing(pointing: pd.DataFrame) -> dict[str, object]:
    """Return a compact summary of a normalized pointing dataframe."""
    required = {"timestamp", "ra_deg", "dec_deg", "month"}

    missing_columns = required.difference(pointing.columns)
    if missing_columns:
        raise ValueError(
            f"Missing required pointing columns: {sorted(missing_columns)}"
        )

    return {
        "n_rows": len(pointing),
        "start_time": pointing["timestamp"].min(),
        "end_time": pointing["timestamp"].max(),
        "months": sorted(pointing["month"].unique().tolist()),
        "ra_min_deg": float(pointing["ra_deg"].min()),
        "ra_max_deg": float(pointing["ra_deg"].max()),
        "dec_min_deg": float(pointing["dec_deg"].min()),
        "dec_max_deg": float(pointing["dec_deg"].max()),
    }
