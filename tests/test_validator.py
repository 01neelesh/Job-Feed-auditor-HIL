"""Unit tests for the deterministic job listing validator module."""

from pathlib import Path

import pandas as pd
import pytest

from src.ingestion import load_jobs_csv
from src.validator import (
    REQUIRED_FIELDS,
    VALIDATION_COLUMNS,
    validate_job,
    validate_jobs,
)


def _make_valid_job(**overrides: object) -> dict[str, object]:
    """Create a complete, valid job dictionary with optional field overrides."""
    job: dict[str, object] = {
        "job_id": "JOB-100",
        "title": "Android Developer",
        "company": "Nimbus Apps",
        "salary": "10-14 LPA",
        "experience": "2-4 years",
        "description": "Build and maintain Kotlin Android applications.",
        "apply_url": "https://careers.nimbusapps.example.com/jobs/android-dev",
        "source": "LinkedIn",
    }
    job.update(overrides)
    return job


def test_validate_job_completely_valid() -> None:
    """Verify a complete, clean listing receives 'valid' status with empty lists."""
    result = validate_job(_make_valid_job())

    assert result == {
        "validation_status": "valid",
        "errors": [],
        "warnings": [],
        "suspicious_indicators": [],
    }


@pytest.mark.parametrize("missing_field", REQUIRED_FIELDS)
def test_validate_job_missing_required_fields(missing_field: str) -> None:
    """Verify missing any required field marks the listing invalid."""
    result = validate_job(_make_valid_job(**{missing_field: ""}))

    assert result["validation_status"] == "invalid"
    assert f"Missing required field: {missing_field}" in result["errors"]


def test_validate_job_missing_salary_and_experience_warnings() -> None:
    """Verify missing salary and experience trigger warnings without invalidating."""
    result = validate_job(_make_valid_job(salary="", experience=None))

    assert result["validation_status"] == "warning"
    assert result["errors"] == []
    assert result["suspicious_indicators"] == []
    assert "Missing optional field: salary" in result["warnings"]
    assert "Missing optional field: experience" in result["warnings"]


@pytest.mark.parametrize(
    "bad_url",
    [
        "not-a-valid-url",
        "careers.example.com/apply",
        "https://",
        "https://example .com/apply",
        "https://example.com:99999/apply",
        "https://localhost_only_no_tld",
    ],
)
def test_validate_job_invalid_url(bad_url: str) -> None:
    """Verify malformed apply_url values mark the listing invalid."""
    result = validate_job(_make_valid_job(apply_url=bad_url))

    assert result["validation_status"] == "invalid"
    assert any("Invalid apply_url" in err for err in result["errors"])


@pytest.mark.parametrize(
    "unsupported_url",
    [
        "ftp://files.example.com/jobs/1",
        "javascript:alert(1)",
        "mailto:jobs@example.com",
        "file:///C:/jobs/apply.html",
    ],
)
def test_validate_job_unsupported_url_scheme(unsupported_url: str) -> None:
    """Verify non-HTTP/HTTPS URL schemes are rejected as invalid."""
    result = validate_job(_make_valid_job(apply_url=unsupported_url))

    assert result["validation_status"] == "invalid"
    assert any("unsupported scheme" in err for err in result["errors"])


def test_validate_job_http_url_accepted() -> None:
    """Verify standard HTTP URLs are accepted alongside HTTPS."""
    result = validate_job(_make_valid_job(apply_url="http://jobs.example.com/apply"))

    assert result["validation_status"] == "valid"
    assert result["errors"] == []


@pytest.mark.parametrize(
    ("field", "text", "expected_phrase"),
    [
        ("description", "Pay a refundable registration fee of Rs 1500.", "registration fee"),
        ("description", "Candidates must pay to apply via link.", "pay to apply"),
        ("title", "Data Entry (Security Deposit Required)", "security deposit"),
        ("company", "Guaranteed Job Staffing Pvt Ltd", "guaranteed job"),
    ],
)
def test_validate_job_suspicious_keywords(
    field: str,
    text: str,
    expected_phrase: str,
) -> None:
    """Verify suspicious phrases across title, company, and description trigger review."""
    result = validate_job(_make_valid_job(**{field: text}))

    assert result["validation_status"] == "needs_review"
    assert result["errors"] == []
    assert expected_phrase in result["suspicious_indicators"]


@pytest.mark.parametrize(
    "mixed_case_description",
    [
        "Please submit a REGISTRATION FEE before interview.",
        "Pay   To\nApply for immediate onboarding.",
        "Refundable SeCuRiTy DePoSiT required.",
        "100% GUARANTEED JOB placement!",
    ],
)
def test_validate_job_case_insensitive_keyword_matching(
    mixed_case_description: str,
) -> None:
    """Verify suspicious keyword detection is case- and whitespace-insensitive."""
    result = validate_job(_make_valid_job(description=mixed_case_description))

    assert result["validation_status"] == "needs_review"
    assert len(result["suspicious_indicators"]) == 1


def test_validate_job_warnings_and_suspicious_indicators_precedence() -> None:
    """Verify needs_review takes precedence over warning while keeping warning details."""
    result = validate_job(
        _make_valid_job(
            salary="",
            experience="",
            description="Submit a registration fee to confirm slot.",
        )
    )

    assert result["validation_status"] == "needs_review"
    assert result["errors"] == []
    assert "registration fee" in result["suspicious_indicators"]
    assert "Missing optional field: salary" in result["warnings"]
    assert "Missing optional field: experience" in result["warnings"]


def test_validate_job_invalid_precedence_over_suspicious_and_warning() -> None:
    """Verify invalid takes precedence over needs_review and warning."""
    result = validate_job(
        _make_valid_job(
            company="",
            salary="",
            apply_url="bad-url",
            description="Guaranteed job with registration fee.",
        )
    )

    assert result["validation_status"] == "invalid"
    assert "Missing required field: company" in result["errors"]
    assert any("Invalid apply_url" in err for err in result["errors"])
    assert "Missing optional field: salary" in result["warnings"]
    assert "registration fee" in result["suspicious_indicators"]
    assert "guaranteed job" in result["suspicious_indicators"]


def test_validate_jobs_multiple_rows_and_preserves_original_data() -> None:
    """Verify validate_jobs processes multiple rows without mutating input DataFrame."""
    source_df = pd.DataFrame(
        [
            _make_valid_job(job_id="J1"),
            _make_valid_job(job_id="J2", salary=""),
            _make_valid_job(
                job_id="J3",
                description="Pay a registration fee before joining.",
            ),
            _make_valid_job(job_id="J4", company="", apply_url="ftp://bad.example.com"),
        ]
    )
    snapshot = source_df.copy(deep=True)

    validated_df = validate_jobs(source_df)

    # Original DataFrame must remain untouched.
    pd.testing.assert_frame_equal(source_df, snapshot)

    for col in source_df.columns:
        assert col in validated_df.columns
        assert validated_df[col].tolist() == source_df[col].tolist()

    for col in VALIDATION_COLUMNS:
        assert col in validated_df.columns

    assert validated_df["validation_status"].tolist() == [
        "valid",
        "warning",
        "needs_review",
        "invalid",
    ]
    assert validated_df.loc[2, "suspicious_indicators"] == ["registration fee"]
    assert isinstance(validated_df.loc[0, "errors"], list)


def test_validate_jobs_empty_dataframe_preserves_schema() -> None:
    """Verify an empty DataFrame returns all original and validation columns."""
    empty_df = pd.DataFrame(columns=[*REQUIRED_FIELDS, "salary", "experience"])

    validated_df = validate_jobs(empty_df)

    assert validated_df.empty
    for col in (*REQUIRED_FIELDS, "salary", "experience", *VALIDATION_COLUMNS):
        assert col in validated_df.columns


def test_validate_sample_jobs_csv() -> None:
    """Verify validator flags expected statuses on data/input/jobs.csv."""
    sample_path = Path(__file__).resolve().parent.parent / "data" / "input" / "jobs.csv"
    df = load_jobs_csv(sample_path)

    validated_df = validate_jobs(df)

    assert len(validated_df) == 10
    assert validated_df.loc[0, "validation_status"] == "valid"        # JOB-001
    assert validated_df.loc[1, "validation_status"] == "warning"      # JOB-002 missing salary
    assert validated_df.loc[4, "validation_status"] == "needs_review" # JOB-004 registration fee
    assert validated_df.loc[5, "validation_status"] == "invalid"      # JOB-005 invalid URL
    assert validated_df.loc[6, "validation_status"] == "invalid"      # JOB-006 missing company
    assert validated_df.loc[7, "validation_status"] == "warning"      # JOB-007 missing experience
