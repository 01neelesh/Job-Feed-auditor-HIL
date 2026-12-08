"""Unit tests for the deterministic duplicate detector module."""

from pathlib import Path

import pandas as pd
import pytest

from src.deduplicator import (
    DUPLICATE_COLUMNS,
    detect_duplicates,
    normalize_duplicate_text,
    normalize_job_url,
)
from src.ingestion import load_jobs_csv


def _make_job(
    job_id: str = "JOB-1",
    title: str = "Backend Engineer",
    company: str = "Acme Corp",
    apply_url: str = "https://acme.example.com/jobs/1",
    source: str = "LinkedIn",
) -> dict[str, object]:
    """Build a minimal job dictionary for duplicate detection tests."""
    return {
        "job_id": job_id,
        "title": title,
        "company": company,
        "salary": "10-14 LPA",
        "experience": "2-4 years",
        "description": "Build APIs.",
        "apply_url": apply_url,
        "source": source,
    }


def test_detect_duplicates_same_job_id() -> None:
    """Verify repeated job IDs are classified as confirmed duplicates."""
    df = pd.DataFrame(
        [
            _make_job(job_id="JOB-101", apply_url="https://a.example.com/1", title="Role A", company="Comp A"),
            _make_job(job_id="JOB-101", apply_url="https://b.example.com/2", title="Role B", company="Comp B"),
        ]
    )

    result = detect_duplicates(df)

    assert result["duplicate_status"].tolist() == ["unique", "duplicate"]
    assert result.loc[0, "duplicate_of_row"] is None
    assert result.loc[1, "duplicate_of_row"] == 0
    assert result.loc[0, "duplicate_group_id"] == result.loc[1, "duplicate_group_id"]
    assert result.loc[1, "duplicate_reason"] == "same_job_id"


def test_detect_duplicates_same_url_fragments_and_trailing_slash() -> None:
    """Verify URL matching ignores fragments/trailing slashes while keeping query params."""
    df = pd.DataFrame(
        [
            _make_job(
                job_id="JOB-1",
                title="Role A",
                company="Comp A",
                apply_url="https://careers.example.com/apply/?id=42#top",
            ),
            _make_job(
                job_id="JOB-2",
                title="Role B",
                company="Comp B",
                apply_url="https://careers.example.com/apply?id=42#details",
            ),
            _make_job(
                job_id="JOB-3",
                title="Role C",
                company="Comp C",
                apply_url="https://careers.example.com/apply?id=99",
            ),
        ]
    )

    result = detect_duplicates(df)

    assert result["duplicate_status"].tolist() == ["unique", "duplicate", "unique"]
    assert result.loc[1, "duplicate_of_row"] == 0
    assert result.loc[1, "duplicate_reason"] == "same_apply_url"
    assert result.loc[2, "duplicate_group_id"] is None


def test_detect_duplicates_same_title_and_company_possible_duplicate() -> None:
    """Verify matching title + company without ID/URL match is possible_duplicate."""
    df = pd.DataFrame(
        [
            _make_job(
                job_id="JOB-1",
                title="Python Developer",
                company="DataCraft Labs",
                apply_url="https://datacraft.example.com/jobs/1",
                source="LinkedIn",
            ),
            _make_job(
                job_id="JOB-2",
                title="Python Developer",
                company="DataCraft Labs",
                apply_url="https://indeed.example.com/jobs/999",
                source="Indeed",
            ),
        ]
    )

    result = detect_duplicates(df)

    assert result["duplicate_status"].tolist() == ["unique", "possible_duplicate"]
    assert result.loc[0, "duplicate_of_row"] is None
    assert result.loc[1, "duplicate_of_row"] == 0
    assert result.loc[0, "duplicate_group_id"] == result.loc[1, "duplicate_group_id"]
    assert result.loc[1, "duplicate_reason"] == "same_title_company"


def test_detect_duplicates_different_sources_same_url() -> None:
    """Verify two different sources posting the same apply URL are duplicates."""
    df = pd.DataFrame(
        [
            _make_job(
                job_id="LI-1",
                title="Cloud Engineer",
                company="SkyScale",
                apply_url="https://skyscale.example.com/careers/cloud",
                source="LinkedIn",
            ),
            _make_job(
                job_id="NK-9",
                title="Cloud Support",
                company="SkyScale Systems",
                apply_url="https://skyscale.example.com/careers/cloud/",
                source="Naukri",
            ),
        ]
    )

    result = detect_duplicates(df)

    assert result["duplicate_status"].tolist() == ["unique", "duplicate"]
    assert result.loc[1, "duplicate_of_row"] == 0
    assert result.loc[1, "duplicate_reason"] == "same_apply_url"


def test_detect_duplicates_different_companies_same_title_not_duplicate() -> None:
    """Verify same title across different companies is NOT flagged as duplicate."""
    df = pd.DataFrame(
        [
            _make_job(
                job_id="JOB-1",
                title="Software Engineer",
                company="Alpha Tech",
                apply_url="https://alpha.example.com/jobs/1",
            ),
            _make_job(
                job_id="JOB-2",
                title="Software Engineer",
                company="Beta Systems",
                apply_url="https://beta.example.com/jobs/1",
            ),
        ]
    )

    result = detect_duplicates(df)

    assert result["duplicate_status"].tolist() == ["unique", "unique"]
    assert result["duplicate_group_id"].tolist() == [None, None]
    assert result["duplicate_of_row"].tolist() == [None, None]
    assert result["duplicate_reason"].tolist() == [None, None]


def test_detect_duplicates_case_and_whitespace_normalization() -> None:
    """Verify case and whitespace differences still match across all rules."""
    df = pd.DataFrame(
        [
            _make_job(
                job_id="  job-010 ",
                title="Senior   Data Analyst",
                company="Nova   Tech",
                apply_url="  HTTPS://Nova.Example.COM/jobs/10/ ",
            ),
            _make_job(
                job_id="JOB-010",
                title="Role X",
                company="Other Y",
                apply_url="https://other.example.com/x",
            ),
            _make_job(
                job_id="JOB-020",
                title="Role Z",
                company="Other W",
                apply_url="httpS://nova.example.com/jobs/10#section",
            ),
            _make_job(
                job_id="JOB-030",
                title=" senior data analyst ",
                company="nova tech",
                apply_url="https://board.example.com/posting/30",
            ),
        ]
    )

    result = detect_duplicates(df)

    assert result["duplicate_status"].tolist() == [
        "unique",
        "duplicate",
        "duplicate",
        "possible_duplicate",
    ]
    assert result.loc[1, "duplicate_of_row"] == 0
    assert result.loc[2, "duplicate_of_row"] == 0
    assert result.loc[3, "duplicate_of_row"] == 0
    assert len({result.loc[i, "duplicate_group_id"] for i in range(4)}) == 1


def test_detect_duplicates_blank_job_ids_and_urls_ignored() -> None:
    """Verify blank/missing job IDs and URLs do not match each other as duplicates."""
    df = pd.DataFrame(
        [
            _make_job(job_id="", title="Role A", company="Comp A", apply_url=""),
            _make_job(job_id="   ", title="Role B", company="Comp B", apply_url="   "),
            _make_job(job_id=None, title="Role C", company="", apply_url=None),
            _make_job(job_id="", title="Role C", company="", apply_url="not-a-valid-url"),
        ]
    )

    result = detect_duplicates(df)

    assert result["duplicate_status"].tolist() == ["unique", "unique", "unique", "unique"]
    assert result["duplicate_group_id"].tolist() == [None, None, None, None]
    assert result["duplicate_of_row"].tolist() == [None, None, None, None]


def test_detect_duplicates_multiple_duplicates_in_one_group() -> None:
    """Verify three occurrences of the same job share one group and point to row 0."""
    df = pd.DataFrame(
        [
            _make_job(job_id="J-500", title="DevOps", company="CloudCo", apply_url="https://cloud.example.com/1"),
            _make_job(job_id="J-500", title="DevOps", company="CloudCo", apply_url="https://cloud.example.com/1"),
            _make_job(job_id="J-500", title="DevOps", company="CloudCo", apply_url="https://cloud.example.com/1"),
        ]
    )

    result = detect_duplicates(df)

    assert result["duplicate_status"].tolist() == ["unique", "duplicate", "duplicate"]
    assert result["duplicate_of_row"].tolist() == [None, 0, 0]
    assert result.loc[0, "duplicate_group_id"] == "DUP-0001"
    assert result.loc[1, "duplicate_group_id"] == "DUP-0001"
    assert result.loc[2, "duplicate_group_id"] == "DUP-0001"


def test_detect_duplicates_multiple_rules_retained() -> None:
    """Verify a record matching by ID, URL, and title+company keeps all reasons."""
    df = pd.DataFrame(
        [
            _make_job(
                job_id="JOB-9",
                title="QA Engineer",
                company="TestLab",
                apply_url="https://testlab.example.com/qa",
            ),
            _make_job(
                job_id="job-9",
                title="QA Engineer",
                company="TestLab",
                apply_url="https://testlab.example.com/qa/#apply",
            ),
        ]
    )

    result = detect_duplicates(df)

    assert result.loc[1, "duplicate_status"] == "duplicate"
    assert result.loc[1, "duplicate_of_row"] == 0
    reason = result.loc[1, "duplicate_reason"]
    assert "same_job_id" in reason
    assert "same_apply_url" in reason
    assert "same_title_company" in reason


def test_detect_duplicates_preserves_original_dataframe_order_and_index() -> None:
    """Verify original DataFrame, row count, order, values, and custom index stay intact."""
    source_df = pd.DataFrame(
        [
            _make_job(job_id="A", apply_url="https://a.example.com/1"),
            _make_job(job_id="A", apply_url="https://a.example.com/1"),
            _make_job(job_id="B", title="Unique Role", company="UniqueCo", apply_url="https://b.example.com/2"),
        ],
        index=[10, 25, 42],
    )
    snapshot = source_df.copy(deep=True)

    result = detect_duplicates(source_df)

    # Original DataFrame is unchanged.
    pd.testing.assert_frame_equal(source_df, snapshot)

    # Row count, order, custom index, and original columns/values are preserved.
    assert len(result) == 3
    assert result.index.tolist() == [10, 25, 42]
    for col in source_df.columns:
        assert result[col].tolist() == source_df[col].tolist()
    for col in DUPLICATE_COLUMNS:
        assert col in result.columns
    assert result.loc[25, "duplicate_of_row"] == 0


def test_detect_duplicates_empty_dataframe_and_missing_columns() -> None:
    """Verify empty DataFrames and DataFrames missing optional columns don't crash."""
    empty_df = pd.DataFrame(columns=["job_id", "title", "company", "apply_url"])
    empty_result = detect_duplicates(empty_df)

    assert empty_result.empty
    for col in ("job_id", "title", "company", "apply_url", *DUPLICATE_COLUMNS):
        assert col in empty_result.columns

    partial_df = pd.DataFrame([{"title": "Analyst", "company": "FinCo"}, {"title": "Analyst", "company": "FinCo"}])
    partial_result = detect_duplicates(partial_df)
    assert partial_result["duplicate_status"].tolist() == ["unique", "possible_duplicate"]
    assert partial_result.loc[1, "duplicate_reason"] == "same_title_company"


def test_detect_duplicates_sample_jobs_csv() -> None:
    """Verify end-to-end duplicate detection on data/input/jobs.csv."""
    sample_path = Path(__file__).resolve().parent.parent / "data" / "input" / "jobs.csv"
    df = load_jobs_csv(sample_path)

    result = detect_duplicates(df)

    assert len(result) == 10
    # Row 0 and Row 3 are exact duplicates of JOB-001.
    assert result.loc[0, "duplicate_status"] == "unique"
    assert result.loc[0, "duplicate_of_row"] is None
    assert result.loc[3, "duplicate_status"] == "duplicate"
    assert result.loc[3, "duplicate_of_row"] == 0
    assert result.loc[0, "duplicate_group_id"] == result.loc[3, "duplicate_group_id"]
    assert "same_job_id" in result.loc[3, "duplicate_reason"]
    assert "same_apply_url" in result.loc[3, "duplicate_reason"]
    assert "same_title_company" in result.loc[3, "duplicate_reason"]
    # Remaining rows should be unique with no group ID.
    for idx in (1, 2, 4, 5, 6, 7, 8, 9):
        assert result.loc[idx, "duplicate_status"] == "unique"
        assert result.loc[idx, "duplicate_group_id"] is None


def test_normalization_helpers_direct() -> None:
    """Verify helper functions normalize text and URLs deterministically."""
    assert normalize_duplicate_text("  AI   Engineer ") == "ai engineer"
    assert normalize_duplicate_text(None) == ""
    assert normalize_job_url("HTTPS://Example.COM/jobs/1/#frag") == "https://example.com/jobs/1"
    assert normalize_job_url("https://example.com/jobs?a=1&b=2") == "https://example.com/jobs?a=1&b=2"
    assert normalize_job_url("") == ""


def test_detect_duplicates_possible_duplicate_followed_by_confirmed_duplicate() -> None:
    """Verify a confirmed duplicate of a possible_duplicate stays linked cleanly."""
    df = pd.DataFrame(
        [
            _make_job(job_id="J1", title="Data Engineer", company="Acme", apply_url="https://a.example.com/1"),
            _make_job(job_id="J2", title="Data Engineer", company="Acme", apply_url="https://b.example.com/2"),
            _make_job(job_id="J2", title="Data Engineer", company="Acme", apply_url="https://b.example.com/2"),
        ]
    )

    result = detect_duplicates(df)

    assert result["duplicate_status"].tolist() == ["unique", "possible_duplicate", "duplicate"]
    assert result["duplicate_of_row"].tolist() == [None, 0, 1]
    assert result["duplicate_group_id"].tolist() == ["DUP-0001", "DUP-0001", "DUP-0001"]
