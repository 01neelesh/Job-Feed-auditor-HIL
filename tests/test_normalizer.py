"""Unit tests for the salary and experience normalizer module."""

from pathlib import Path

import pandas as pd
import pytest

from src.ingestion import load_jobs_csv
from src.normalizer import (
    EXPERIENCE_COLUMNS,
    SALARY_COLUMNS,
    normalize_experience,
    normalize_jobs,
    normalize_salary,
)


@pytest.mark.parametrize(
    ("raw_salary", "expected_min", "expected_max", "expected_currency", "expected_period"),
    [
        ("10-14 LPA", 10.0, 14.0, "INR", "annual"),
        ("4.5-6 LPA", 4.5, 6.0, "INR", "annual"),
        ("10 to 14 LPA", 10.0, 14.0, "INR", "annual"),
        ("12 LPA", 12.0, 12.0, "INR", "annual"),
        ("INR 8-12 LPA", 8.0, 12.0, "INR", "annual"),
        ("15000/month", 15000.0, 15000.0, "INR", "monthly"),
        ("15,000/month", 15000.0, 15000.0, "INR", "monthly"),
        ("25k/month", 25000.0, 25000.0, "INR", "monthly"),
        ("25 thousand/month", 25000.0, 25000.0, "INR", "monthly"),
        ("20-25k/month", 20000.0, 25000.0, "INR", "monthly"),
        ("Rs 18000 per month", 18000.0, 18000.0, "INR", "monthly"),
    ],
)
def test_normalize_salary_valid_inr_formats(
    raw_salary: str,
    expected_min: float,
    expected_max: float,
    expected_currency: str,
    expected_period: str,
) -> None:
    """Verify valid annual LPA and monthly INR salary strings normalize accurately."""
    result = normalize_salary(raw_salary)

    assert result == {
        "salary_min": expected_min,
        "salary_max": expected_max,
        "salary_currency": expected_currency,
        "salary_period": expected_period,
        "salary_status": "normalized",
    }


@pytest.mark.parametrize("raw_salary", ["", "   ", None, float("nan")])
def test_normalize_salary_missing(raw_salary: object) -> None:
    """Verify empty, whitespace, None, and NaN salaries are marked missing."""
    result = normalize_salary(raw_salary)

    assert result == {
        "salary_min": None,
        "salary_max": None,
        "salary_currency": None,
        "salary_period": None,
        "salary_status": "missing",
    }


@pytest.mark.parametrize(
    "raw_salary",
    [
        "USD 45/hr + equity",
        "USD 45/hr + equity (negotiable)",
        "USD 2000/month",
        "$3000/month",
        "EUR 4000/month",
        "15000",
        "Negotiable",
        "14-10 LPA",
        "30000-20000/month",
        "10-14 LPA + 20% bonus",
    ],
)
def test_normalize_salary_ambiguous_or_foreign_needs_review(raw_salary: str) -> None:
    """Verify foreign currencies, inverted ranges, and unsupported formats need review."""
    result = normalize_salary(raw_salary)

    assert result == {
        "salary_min": None,
        "salary_max": None,
        "salary_currency": None,
        "salary_period": None,
        "salary_status": "needs_review",
    }


def test_normalize_salary_does_not_misread_k_in_words() -> None:
    """Ensure 'k' inside unrelated words does not trigger 1000x scaling."""
    assert normalize_salary("15000/month")["salary_min"] == 15000.0
    assert normalize_salary("15000/month (5 days week)")["salary_status"] == "needs_review"


@pytest.mark.parametrize(
    ("raw_exp", "expected_min", "expected_max"),
    [
        ("2-4 years", 2.0, 4.0),
        ("0-1 years", 0.0, 1.0),
        ("1.5 to 3 yrs", 1.5, 3.0),
        ("Fresher", 0.0, 0.0),
        ("fresher", 0.0, 0.0),
        ("4+ years", 4.0, None),
        ("2 years", 2.0, 2.0),
        ("1 year", 1.0, 1.0),
    ],
)
def test_normalize_experience_valid_formats(
    raw_exp: str,
    expected_min: float,
    expected_max: float | None,
) -> None:
    """Verify standard year ranges, Fresher, open-ended, and single-year values."""
    result = normalize_experience(raw_exp)

    assert result == {
        "experience_min_years": expected_min,
        "experience_max_years": expected_max,
        "experience_status": "normalized",
    }


@pytest.mark.parametrize("raw_exp", ["", "   ", None, float("nan")])
def test_normalize_experience_missing(raw_exp: object) -> None:
    """Verify empty, whitespace, None, and NaN experience values are marked missing."""
    result = normalize_experience(raw_exp)

    assert result == {
        "experience_min_years": None,
        "experience_max_years": None,
        "experience_status": "missing",
    }


@pytest.mark.parametrize(
    "raw_exp",
    [
        "6 months",
        "0-6 months",
        "Entry level",
        "Level 2",
        "4-2 years",
        "2-4",
    ],
)
def test_normalize_experience_unsupported_needs_review(raw_exp: str) -> None:
    """Verify non-year units, inverted ranges, and ambiguous strings need review."""
    result = normalize_experience(raw_exp)

    assert result == {
        "experience_min_years": None,
        "experience_max_years": None,
        "experience_status": "needs_review",
    }


def test_normalize_jobs_preserves_original_dataframe_and_values() -> None:
    """Verify normalize_jobs does not mutate input DataFrame and keeps source data."""
    source_df = pd.DataFrame(
        [
            {
                "job_id": "JOB-1",
                "title": "Android Developer",
                "company": "Nimbus",
                "salary": "10-14 LPA",
                "experience": "2-4 years",
                "description": "Kotlin",
                "apply_url": "https://example.com/1",
                "source": "LinkedIn",
            },
            {
                "job_id": "JOB-2",
                "title": "Full Stack Developer",
                "company": "Veridian",
                "salary": "USD 45/hr + equity",
                "experience": "4+ years",
                "description": "React",
                "apply_url": "https://example.com/2",
                "source": "Wellfound",
            },
        ]
    )
    snapshot = source_df.copy(deep=True)

    normalized_df = normalize_jobs(source_df)

    # Original DataFrame must remain untouched.
    pd.testing.assert_frame_equal(source_df, snapshot)

    # All original columns and values must remain intact in the output.
    for col in source_df.columns:
        assert col in normalized_df.columns
        assert normalized_df[col].tolist() == source_df[col].tolist()

    for col in (*SALARY_COLUMNS, *EXPERIENCE_COLUMNS):
        assert col in normalized_df.columns

    assert normalized_df.loc[0, "salary_min"] == 10.0
    assert normalized_df.loc[0, "salary_max"] == 14.0
    assert normalized_df.loc[0, "salary_currency"] == "INR"
    assert normalized_df.loc[0, "salary_period"] == "annual"
    assert normalized_df.loc[0, "salary_status"] == "normalized"
    assert normalized_df.loc[1, "salary_status"] == "needs_review"
    assert normalized_df.loc[1, "experience_min_years"] == 4.0
    assert pd.isna(normalized_df.loc[1, "experience_max_years"])


def test_normalize_jobs_empty_dataframe_preserves_schema() -> None:
    """Verify an empty DataFrame gets all normalized columns without crashing."""
    empty_df = pd.DataFrame(columns=["job_id", "salary", "experience"])

    normalized_df = normalize_jobs(empty_df)

    assert normalized_df.empty
    for col in ("job_id", "salary", "experience", *SALARY_COLUMNS, *EXPERIENCE_COLUMNS):
        assert col in normalized_df.columns


def test_normalize_jobs_missing_required_columns_raises() -> None:
    """Verify a clear ValueError is raised when salary or experience is missing."""
    df = pd.DataFrame([{"job_id": "JOB-1", "title": "Dev"}])

    with pytest.raises(ValueError, match="missing required column"):
        normalize_jobs(df)


def test_normalize_sample_jobs_csv() -> None:
    """Verify end-to-end ingestion + normalization on data/input/jobs.csv."""
    sample_path = Path(__file__).resolve().parent.parent / "data" / "input" / "jobs.csv"
    raw_df = load_jobs_csv(sample_path)

    normalized_df = normalize_jobs(raw_df)

    assert len(normalized_df) == 10
    # Row 0: 10-14 LPA, 2-4 years
    assert normalized_df.loc[0, "salary_status"] == "normalized"
    assert normalized_df.loc[0, "salary_period"] == "annual"
    # Row 1: missing salary
    assert normalized_df.loc[1, "salary_status"] == "missing"
    # Row 2: 15000/month
    assert normalized_df.loc[2, "salary_min"] == 15000.0
    assert normalized_df.loc[2, "salary_period"] == "monthly"
    # Row 7: missing experience
    assert normalized_df.loc[7, "experience_status"] == "missing"
    # Row 8: USD 45/hr + equity (negotiable), 4+ years
    assert normalized_df.loc[8, "salary_status"] == "needs_review"
    assert normalized_df.loc[8, "experience_min_years"] == 4.0
    assert pd.isna(normalized_df.loc[8, "experience_max_years"])
    # Row 9: 4.5-6 LPA
    assert normalized_df.loc[9, "salary_min"] == 4.5
    assert normalized_df.loc[9, "salary_max"] == 6.0
