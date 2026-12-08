"""Unit tests for the CSV ingestion module."""

from pathlib import Path

import pandas as pd
import pytest

from src.ingestion import REQUIRED_COLUMNS, load_jobs_csv


def test_load_jobs_csv_success(tmp_path: Path) -> None:
    """Verify loading a valid CSV preserves values and all required columns."""
    csv_file = tmp_path / "valid_jobs.csv"
    csv_file.write_text(
        "job_id,title,company,salary,experience,description,apply_url,source\n"
        "001,Android Developer,Nimbus Apps,10-14 LPA,2-4 years,"
        "\"Build Kotlin apps\",https://example.com/apply,LinkedIn\n",
        encoding="utf-8",
    )

    df = load_jobs_csv(csv_file)

    assert isinstance(df, pd.DataFrame)
    assert list(df.columns) == list(REQUIRED_COLUMNS)
    assert len(df) == 1
    assert df.loc[0, "job_id"] == "001"
    assert df.loc[0, "title"] == "Android Developer"
    assert df.loc[0, "salary"] == "10-14 LPA"


def test_load_sample_jobs_csv() -> None:
    """Verify the sample jobs.csv dataset loads cleanly with 10 rows."""
    sample_path = Path(__file__).resolve().parent.parent / "data" / "input" / "jobs.csv"

    df = load_jobs_csv(sample_path)

    assert len(df) == 10
    assert all(col in df.columns for col in REQUIRED_COLUMNS)


def test_load_jobs_csv_missing_required_columns(tmp_path: Path) -> None:
    """Verify a clear ValueError is raised when mandatory columns are absent."""
    csv_file = tmp_path / "missing_cols.csv"
    csv_file.write_text(
        "job_id,title,company\n"
        "JOB-1,Python Developer,DataCraft Labs\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Missing required CSV column"):
        load_jobs_csv(csv_file)


def test_load_jobs_csv_empty_cells_preserved(tmp_path: Path) -> None:
    """Verify empty cells do not crash and original text values stay intact."""
    csv_file = tmp_path / "empty_cells.csv"
    csv_file.write_text(
        "job_id,title,company,salary,experience,description,apply_url,source\n"
        "JOB-2,Python Developer,, ,2 years,Backend API work,https://example.com,Indeed\n"
        "JOB-3,QA Engineer,Acme,,,,https://example.com/qa,Naukri\n",
        encoding="utf-8",
    )

    df = load_jobs_csv(csv_file)

    assert len(df) == 2
    assert df.loc[0, "company"] == ""
    assert df.loc[0, "salary"] == " "
    assert df.loc[1, "salary"] == ""
    assert df.loc[1, "experience"] == ""
    assert df.loc[1, "description"] == ""


def test_load_jobs_csv_nonexistent_file(tmp_path: Path) -> None:
    """Verify FileNotFoundError is raised for a missing file path."""
    missing_path = tmp_path / "does_not_exist.csv"

    with pytest.raises(FileNotFoundError, match="CSV file not found"):
        load_jobs_csv(missing_path)


def test_load_jobs_csv_directory_path_invalid(tmp_path: Path) -> None:
    """Verify ValueError is raised when a directory path is passed instead of a file."""
    with pytest.raises(ValueError, match="Expected a file path"):
        load_jobs_csv(tmp_path)


def test_load_jobs_csv_empty_file(tmp_path: Path) -> None:
    """Verify ValueError is raised when the CSV file is completely empty."""
    empty_file = tmp_path / "empty.csv"
    empty_file.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="CSV file is empty"):
        load_jobs_csv(empty_file)
