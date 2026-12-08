"""Unit tests for the Human-in-the-Loop (HIL) review routing module."""

import json
from pathlib import Path

import pandas as pd
import pytest

from src.review import (
    OUTPUT_FILENAMES,
    REVIEW_COLUMNS,
    export_review_outputs,
    route_for_review,
    route_job_for_review,
    split_review_outputs,
)


def _make_enriched_job(**overrides: object) -> dict[str, object]:
    """Build a complete enriched job record passing all upstream stages."""
    job: dict[str, object] = {
        "job_id": "JOB-1",
        "title": "Android Developer",
        "company": "Nimbus Apps",
        "salary": "10-14 LPA",
        "experience": "2-4 years",
        "description": "Build Kotlin Android apps.",
        "apply_url": "https://careers.nimbusapps.example.com/jobs/1",
        "source": "LinkedIn",
        "salary_status": "normalized",
        "experience_status": "normalized",
        "validation_status": "valid",
        "errors": [],
        "warnings": [],
        "suspicious_indicators": [],
        "duplicate_status": "unique",
        "duplicate_group_id": None,
        "duplicate_of_row": None,
        "duplicate_reason": None,
        "job_category": "Native Android",
        "secondary_categories": [],
        "required_skills": ["Kotlin", "Jetpack Compose"],
        "experience_level": "Mid",
        "work_mode": "Hybrid",
        "confidence_score": 0.92,
        "classification_reason": "Native Android Kotlin listing.",
        "classification_status": "classified",
    }
    job.update(overrides)
    return job


def test_route_valid_listing_to_verified() -> None:
    """Verify a clean validated, unique, classified listing routes to verified."""
    result = route_job_for_review(_make_enriched_job())

    assert result["review_status"] == "verified"
    assert result["human_decision"] == ""
    assert "Passed all automated checks" in result["review_reason"]


def test_route_valid_with_optional_warning_to_verified() -> None:
    """Verify validation_status='warning' without review flags still verifies."""
    result = route_job_for_review(
        _make_enriched_job(
            salary="",
            salary_status="missing",
            validation_status="warning",
            warnings=["Missing optional field: salary"],
        )
    )

    assert result["review_status"] == "verified"
    assert "optional field warnings" in result["review_reason"]


def test_route_invalid_listing_to_rejected() -> None:
    """Verify validation_status='invalid' routes to rejected."""
    result = route_job_for_review(
        _make_enriched_job(
            apply_url="not-a-valid-url",
            validation_status="invalid",
            errors=["Invalid apply_url: missing URL scheme (expected http or https)"],
        )
    )

    assert result["review_status"] == "rejected"
    assert "Validation invalid" in result["review_reason"]
    assert "Invalid apply_url" in result["review_reason"]


def test_route_suspicious_indicator_to_human_review_not_fraud_rejected() -> None:
    """Verify suspicious phrases route to needs_human_review and never label fraud."""
    result = route_job_for_review(
        _make_enriched_job(
            validation_status="needs_review",
            suspicious_indicators=["registration fee"],
        )
    )

    assert result["review_status"] == "needs_human_review"
    assert result["human_decision"] == ""
    assert "registration fee" in result["review_reason"]
    assert "fraud" not in result["review_reason"].lower()


def test_route_possible_duplicate_to_human_review() -> None:
    """Verify possible_duplicate routes to needs_human_review."""
    result = route_job_for_review(
        _make_enriched_job(
            duplicate_status="possible_duplicate",
            duplicate_group_id="DUP-0001",
            duplicate_of_row=0,
            duplicate_reason="same_title_company",
        )
    )

    assert result["review_status"] == "needs_human_review"
    assert result["human_decision"] == ""
    assert "Possible duplicate" in result["review_reason"]
    assert "same_title_company" in result["review_reason"]


def test_route_confirmed_duplicate_not_verified() -> None:
    """Verify confirmed duplicates are rejected with explicit duplicate reason, not fraud."""
    df = pd.DataFrame(
        [
            _make_enriched_job(job_id="JOB-1", duplicate_status="unique"),
            _make_enriched_job(
                job_id="JOB-1",
                duplicate_status="duplicate",
                duplicate_group_id="DUP-0001",
                duplicate_of_row=0,
                duplicate_reason="same_job_id, same_apply_url",
            ),
        ]
    )

    reviewed = route_for_review(df)
    buckets = split_review_outputs(reviewed)

    assert len(buckets["verified"]) == 1
    assert len(buckets["rejected"]) == 1
    assert reviewed.loc[0, "review_status"] == "verified"
    assert reviewed.loc[1, "review_status"] == "rejected"
    assert "Confirmed duplicate" in reviewed.loc[1, "review_reason"]
    assert "same_job_id" in reviewed.loc[1, "review_reason"]
    assert "fraud" not in reviewed.loc[1, "review_reason"].lower()


def test_route_low_confidence_classification_to_human_review() -> None:
    """Verify classification_status='needs_review' routes to needs_human_review."""
    result = route_job_for_review(
        _make_enriched_job(
            confidence_score=0.62,
            classification_status="needs_review",
            classification_reason="Ambiguous role scope.",
        )
    )

    assert result["review_status"] == "needs_human_review"
    assert result["human_decision"] == ""
    assert "AI classification needs review" in result["review_reason"]


def test_route_failed_classification_to_human_review() -> None:
    """Verify classification_status='failed' routes to needs_human_review."""
    result = route_job_for_review(
        _make_enriched_job(
            job_category=None,
            confidence_score=None,
            classification_status="failed",
            classification_reason="Gemini API call failed (RuntimeError).",
        )
    )

    assert result["review_status"] == "needs_human_review"
    assert result["human_decision"] == ""
    assert "AI classification failed" in result["review_reason"]


def test_route_multiple_simultaneous_flags_and_precedence() -> None:
    """Verify rejected overrides review flags while retaining all flag reasons."""
    rejected_multi = route_job_for_review(
        _make_enriched_job(
            validation_status="invalid",
            errors=["Missing required field: company"],
            duplicate_status="possible_duplicate",
            duplicate_reason="same_title_company",
            classification_status="failed",
            classification_reason="Timeout",
        )
    )
    assert rejected_multi["review_status"] == "rejected"
    assert "Validation invalid" in rejected_multi["review_reason"]
    assert "Possible duplicate" in rejected_multi["review_reason"]
    assert "AI classification failed" in rejected_multi["review_reason"]

    review_multi = route_job_for_review(
        _make_enriched_job(
            validation_status="needs_review",
            suspicious_indicators=["security deposit"],
            duplicate_status="possible_duplicate",
            duplicate_reason="same_title_company",
            classification_status="needs_review",
            classification_reason="Low confidence",
            salary_status="needs_review",
        )
    )
    assert review_multi["review_status"] == "needs_human_review"
    assert "security deposit" in review_multi["review_reason"]
    assert "Possible duplicate" in review_multi["review_reason"]
    assert "AI classification needs review" in review_multi["review_reason"]
    assert "Salary format requires human review" in review_multi["review_reason"]


def test_route_empty_dataframe_and_split_outputs() -> None:
    """Verify empty DataFrame preserves schema and produces empty buckets."""
    empty_df = pd.DataFrame(
        columns=["job_id", "validation_status", "duplicate_status", "classification_status"]
    )

    reviewed = route_for_review(empty_df)
    buckets = split_review_outputs(reviewed)

    assert reviewed.empty
    for col in ("job_id", "validation_status", "duplicate_status", "classification_status", *REVIEW_COLUMNS):
        assert col in reviewed.columns

    assert set(buckets.keys()) == {"verified", "needs_human_review", "rejected"}
    for bucket_df in buckets.values():
        assert bucket_df.empty
        assert list(bucket_df.columns) == list(reviewed.columns)


def test_route_missing_expected_status_columns_routes_safely_to_review() -> None:
    """Verify missing status columns route records to needs_human_review instead of crashing."""
    partial_df = pd.DataFrame(
        [
            {"job_id": "JOB-1", "title": "Python Developer"},
            {"job_id": "JOB-2", "title": "Ops Associate", "validation_status": "valid"},
        ]
    )

    reviewed = route_for_review(partial_df)

    assert reviewed["review_status"].tolist() == [
        "needs_human_review",
        "needs_human_review",
    ]
    assert "Missing or unknown validation_status" in reviewed.loc[0, "review_reason"]
    assert "Missing or unknown duplicate_status" in reviewed.loc[0, "review_reason"]
    assert "Missing or unknown classification_status" in reviewed.loc[0, "review_reason"]
    assert reviewed.loc[1, "human_decision"] == ""


def test_route_preserves_original_data_order_index_and_row_count(tmp_path: Path) -> None:
    """Verify immutability, row order, custom index, total row conservation, and CSV export."""
    source_df = pd.DataFrame(
        [
            _make_enriched_job(job_id="J1"),
            _make_enriched_job(
                job_id="J2",
                validation_status="needs_review",
                suspicious_indicators=["pay to apply"],
            ),
            _make_enriched_job(
                job_id="J3",
                validation_status="invalid",
                errors=["Missing required field: apply_url"],
            ),
            _make_enriched_job(
                job_id="J4",
                duplicate_status="possible_duplicate",
                duplicate_of_row=0,
                duplicate_reason="same_title_company",
            ),
        ],
        index=[10, 20, 30, 40],
    )
    snapshot = source_df.copy(deep=True)

    reviewed = route_for_review(source_df)
    buckets = split_review_outputs(reviewed)

    # Original DataFrame must remain untouched.
    pd.testing.assert_frame_equal(source_df, snapshot)

    assert reviewed.index.tolist() == [10, 20, 30, 40]
    pd.testing.assert_frame_equal(reviewed[source_df.columns], source_df)

    total_split_rows = sum(len(bucket) for bucket in buckets.values())
    assert total_split_rows == len(source_df) == 4
    assert buckets["verified"].index.tolist() == [10]
    assert buckets["needs_human_review"].index.tolist() == [20, 40]
    assert buckets["rejected"].index.tolist() == [30]

    written = export_review_outputs(reviewed, tmp_path)
    assert set(written.keys()) == {"verified", "needs_human_review", "rejected"}
    for status, filename in OUTPUT_FILENAMES.items():
        assert written[status] == tmp_path / filename
        assert written[status].is_file()

    assert len(pd.read_csv(written["verified"])) == 1
    assert len(pd.read_csv(written["needs_human_review"])) == 2
    assert len(pd.read_csv(written["rejected"])) == 1


def test_route_classified_missing_job_category_goes_to_review() -> None:
    """Verify missing/blank job_category routes to needs_human_review even if classified."""
    blank_cat = route_job_for_review(_make_enriched_job(job_category=""))
    assert blank_cat["review_status"] == "needs_human_review"
    assert "Missing job_category" in blank_cat["review_reason"]

    no_cat_col_df = pd.DataFrame(
        [
            {
                "job_id": "J1",
                "validation_status": "valid",
                "duplicate_status": "unique",
                "classification_status": "classified",
            }
        ]
    )
    reviewed = route_for_review(no_cat_col_df)
    assert reviewed.loc[0, "review_status"] == "needs_human_review"
    assert "Missing job_category" in reviewed.loc[0, "review_reason"]


def test_route_normalizer_missing_vs_needs_review() -> None:
    """Verify missing salary/experience verify cleanly, while needs_review triggers review."""
    missing_norm = route_job_for_review(
        _make_enriched_job(
            salary="",
            experience="",
            salary_status="missing",
            experience_status="missing",
            validation_status="warning",
        )
    )
    assert missing_norm["review_status"] == "verified"

    salary_review = route_job_for_review(_make_enriched_job(salary_status="needs_review"))
    assert salary_review["review_status"] == "needs_human_review"
    assert "Salary format requires human review" in salary_review["review_reason"]

    exp_review = route_job_for_review(_make_enriched_job(experience_status="needs_review"))
    assert exp_review["review_status"] == "needs_human_review"
    assert "Experience format requires human review" in exp_review["review_reason"]


def test_route_duplicate_index_labels_each_row_in_one_bucket() -> None:
    """Verify duplicate DataFrame index labels still partition every row cleanly."""
    df = pd.DataFrame(
        [
            _make_enriched_job(job_id="J1"),
            _make_enriched_job(job_id="J2", validation_status="invalid", errors=["bad"]),
            _make_enriched_job(job_id="J3", classification_status="needs_review"),
        ],
        index=[5, 5, 9],
    )

    reviewed = route_for_review(df)
    buckets = split_review_outputs(reviewed)

    assert reviewed["review_status"].tolist() == [
        "verified",
        "rejected",
        "needs_human_review",
    ]
    assert len(buckets["verified"]) == 1
    assert len(buckets["rejected"]) == 1
    assert len(buckets["needs_human_review"]) == 1
    assert sum(len(b) for b in buckets.values()) == len(df)


def test_route_confirmed_duplicate_reason_neither_fraud_nor_invalid() -> None:
    """Verify confirmed duplicate rejection text mentions duplicate, not fraud or invalid."""
    result = route_job_for_review(
        _make_enriched_job(
            validation_status="valid",
            duplicate_status="duplicate",
            duplicate_of_row=0,
            duplicate_reason="same_job_id",
        )
    )

    assert result["review_status"] == "rejected"
    reason_lower = result["review_reason"].lower()
    assert "duplicate" in reason_lower
    assert "fraud" not in reason_lower
    assert "invalid" not in reason_lower


def test_route_multiple_rejected_and_review_flags_preserve_all_reasons() -> None:
    """Verify invalid + confirmed duplicate + failed AI preserves every reason."""
    result = route_job_for_review(
        _make_enriched_job(
            validation_status="invalid",
            errors=["Invalid apply_url"],
            duplicate_status="duplicate",
            duplicate_of_row=0,
            duplicate_reason="same_job_id",
            classification_status="failed",
            classification_reason="Timeout",
        )
    )

    assert result["review_status"] == "rejected"
    assert "Validation invalid" in result["review_reason"]
    assert "Confirmed duplicate" in result["review_reason"]
    assert "AI classification failed" in result["review_reason"]


def test_export_review_outputs_empty_buckets_existing_dir_and_list_columns(
    tmp_path: Path,
) -> None:
    """Verify CSV export handles empty buckets, existing dirs, and JSON list serialization."""
    df = pd.DataFrame(
        [
            _make_enriched_job(
                job_id="J1",
                required_skills=["Kotlin", "Jetpack Compose"],
                secondary_categories=["Operations"],
            )
        ]
    )
    reviewed = route_for_review(df)
    snapshot = reviewed.copy(deep=True)

    # Pre-create directory and write once, then overwrite to test existing dir handling.
    out_dir = tmp_path / "existing_out"
    out_dir.mkdir()
    export_review_outputs(reviewed, out_dir)
    written = export_review_outputs(reviewed, out_dir)

    # Exporting must not mutate reviewed DataFrame in memory.
    pd.testing.assert_frame_equal(reviewed, snapshot)

    verified_csv = pd.read_csv(written["verified"])
    assert len(verified_csv) == 1
    assert json.loads(verified_csv.loc[0, "required_skills"]) == [
        "Kotlin",
        "Jetpack Compose",
    ]
    assert json.loads(verified_csv.loc[0, "secondary_categories"]) == ["Operations"]

    # Empty buckets must still produce valid header-only CSVs with all columns.
    for empty_bucket in ("needs_human_review", "rejected"):
        empty_csv = pd.read_csv(written[empty_bucket])
        assert empty_csv.empty
        assert list(empty_csv.columns) == list(reviewed.columns)


def test_route_skipped_classification_handling() -> None:
    """Verify skipped classification stays clean on rejected rows and flags non-rejected."""
    rejected_skipped = route_job_for_review(
        _make_enriched_job(
            validation_status="invalid",
            errors=["Missing required field: company"],
            classification_status="skipped",
            job_category=None,
        )
    )
    assert rejected_skipped["review_status"] == "rejected"
    assert "Unsupported classification_status" not in rejected_skipped["review_reason"]

    non_rejected_skipped = route_job_for_review(
        _make_enriched_job(
            validation_status="valid",
            duplicate_status="unique",
            classification_status="skipped",
            job_category=None,
        )
    )
    assert non_rejected_skipped["review_status"] == "needs_human_review"
    assert "AI classification was skipped" in non_rejected_skipped["review_reason"]


def test_duplicate_of_row_in_memory_and_csv_integer_formatting(tmp_path: Path) -> None:
    """Verify duplicate_of_row keeps integer/None in memory and exports 0/int/blank (not 0.0)."""
    from src.deduplicator import detect_duplicates

    raw_df = pd.DataFrame(
        [
            _make_enriched_job(job_id="J1", apply_url="https://example.com/1", title="Role A"),
            _make_enriched_job(job_id="J2", apply_url="https://example.com/2", title="Role B"),
            _make_enriched_job(job_id="J1", apply_url="https://example.com/1", title="Role A"),
            _make_enriched_job(job_id="J2", apply_url="https://example.com/2", title="Role B"),
        ]
    )
    # Remove pre-baked duplicate columns so detect_duplicates computes them fresh.
    raw_df = raw_df.drop(
        columns=["duplicate_status", "duplicate_group_id", "duplicate_of_row", "duplicate_reason"]
    )

    deduped = detect_duplicates(raw_df)
    reviewed = route_for_review(deduped)

    # In-memory values: None for primaries, exact int 0 / 1 for duplicates.
    assert reviewed.loc[0, "duplicate_of_row"] is None
    assert reviewed.loc[1, "duplicate_of_row"] is None
    assert reviewed.loc[2, "duplicate_of_row"] == 0
    assert reviewed.loc[3, "duplicate_of_row"] == 1
    assert isinstance(reviewed.loc[2, "duplicate_of_row"], int)

    written = export_review_outputs(reviewed, tmp_path)

    verified_raw = pd.read_csv(written["verified"], dtype=str, keep_default_na=False)
    rejected_raw = pd.read_csv(written["rejected"], dtype=str, keep_default_na=False)
    assert verified_raw["duplicate_of_row"].tolist() == ["", ""]
    assert rejected_raw["duplicate_of_row"].tolist() == ["0", "1"]

    # Also verify float64 [0.0, NaN] input coerces cleanly to Int64 on CSV export.
    float_df = pd.DataFrame(
        [
            _make_enriched_job(job_id="J1", duplicate_status="unique", duplicate_of_row=None),
            _make_enriched_job(job_id="J1", duplicate_status="duplicate", duplicate_of_row=0),
        ]
    )
    assert float_df["duplicate_of_row"].dtype == "float64"
    float_reviewed = route_for_review(float_df)
    float_written = export_review_outputs(float_reviewed, tmp_path / "from_float")
    float_rejected = pd.read_csv(float_written["rejected"], dtype=str, keep_default_na=False)
    assert float_rejected["duplicate_of_row"].tolist() == ["0"]
