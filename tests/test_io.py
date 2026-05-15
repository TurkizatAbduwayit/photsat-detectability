"""Tests for PhotSat input/output utilities."""

from pathlib import Path
import zipfile

import pandas as pd
import pytest

from photsat.io import list_zip_files, read_pointing_zip, summarize_pointing


def _write_text_to_zip(zip_path: Path, member_name: str, text: str) -> None:
    with zipfile.ZipFile(zip_path, mode="w") as archive:
        archive.writestr(member_name, text)

"""It can filter CSV correctly."""
def test_list_zip_files_filters_by_suffix(tmp_path):
    zip_path = tmp_path / "example.zip"

    with zipfile.ZipFile(zip_path, mode="w") as archive:
        archive.writestr("folder/a.csv", "x\n1\n")
        archive.writestr("folder/b.txt", "hello")
        archive.writestr("folder/c.csv", "x\n2\n")

    files = list_zip_files(zip_path, suffix=".csv")

    assert files == ["folder/a.csv", "folder/c.csv"]

"""This indicates that `read_pointing_zip` did indeed 
sort by timestamp, ensuring that data of the same 
format was ultimately obtained."""
def test_read_pointing_zip_reads_and_normalizes_monthly_files(tmp_path):
    zip_path = tmp_path / "pointing.zip"

    with zipfile.ZipFile(zip_path, mode="w") as archive:
        archive.writestr(
            "2028/202802.csv",
            "Timestamp,RA_deg,Dec_deg\n" "2028-02-01 00:00:00,20.0,-5.0\n",
        )
        archive.writestr(
            "2028/202801.csv",
            "Timestamp,RA_deg,Dec_deg\n" "2028-01-01 00:00:00,10.0,5.0\n",
        )

    pointing = read_pointing_zip(zip_path)

    assert list(pointing.columns) == [
        "timestamp",
        "ra_deg",
        "dec_deg",
        "year",
        "month",
        "source_file",
    ]
    assert len(pointing) == 2
    assert pointing.loc[0, "timestamp"] == pd.Timestamp("2028-01-01 00:00:00")
    assert pointing.loc[0, "ra_deg"] == 10.0
    assert pointing.loc[0, "dec_deg"] == 5.0
    assert pointing.loc[0, "year"] == 2028
    assert pointing.loc[0, "month"] == 1
    assert pointing.loc[0, "source_file"] == "2028/202801.csv"

"""This test creates a bad CSV file that is missing 
Dec_deg, and then expects an error when the column 
is missing."""
def test_read_pointing_zip_rejects_missing_columns(tmp_path):
    zip_path = tmp_path / "bad_pointing.zip"

    _write_text_to_zip(
        zip_path,
        "2028/202801.csv",
        "Timestamp,RA_deg\n" "2028-01-01 00:00:00,10.0\n",
    )

    with pytest.raises(ValueError, match="Missing required columns"):
        read_pointing_zip(zip_path)

"""no 360 deg RA values should be accepted, 
as they are out of the valid range."""
def test_read_pointing_zip_rejects_invalid_ra(tmp_path):
    zip_path = tmp_path / "bad_ra.zip"

    _write_text_to_zip(
        zip_path,
        "2028/202801.csv",
        "Timestamp,RA_deg,Dec_deg\n" "2028-01-01 00:00:00,360.0,0.0\n",
    )

    with pytest.raises(ValueError, match="RA values"):
        read_pointing_zip(zip_path)

"""check"""
def test_summarize_pointing(tmp_path):
    zip_path = tmp_path / "pointing.zip"

    _write_text_to_zip(
        zip_path,
        "2028/202801.csv",
        "Timestamp,RA_deg,Dec_deg\n"
        "2028-01-01 00:00:00,10.0,5.0\n"
        "2028-01-01 00:01:00,20.0,-5.0\n",
    )

    pointing = read_pointing_zip(zip_path)
    summary = summarize_pointing(pointing)

    assert summary["n_rows"] == 2
    assert summary["start_time"] == pd.Timestamp("2028-01-01 00:00:00")
    assert summary["end_time"] == pd.Timestamp("2028-01-01 00:01:00")
    assert summary["months"] == [1]
    assert summary["ra_min_deg"] == 10.0
    assert summary["ra_max_deg"] == 20.0
    assert summary["dec_min_deg"] == -5.0
    assert summary["dec_max_deg"] == 5.0
