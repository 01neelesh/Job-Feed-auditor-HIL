"""End-to-end orchestration pipeline for Job-Feed-Auditor-HIL."""

from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import time
from typing import Any

import pandas as pd

from src.ai_classifier import CLASSIFICATION_COLUMNS, classify_jobs
from src.deduplicator import detect_duplicates
from src.ingestion import load_jobs_csv
from src.normalizer import normalize_jobs
from src.review import export_review_outputs, route_for_review
from src.validator import validate_jobs

DEFAULT_MANUAL_MINUTES_PER_LISTING: float = 2.0
EXECUTION_REPORT_FILENAME: str = "execution_report.json"

logger = logging.getLogger(__name__)


def resolve_manual_minutes_per_listing(minutes: float | None = None) -> float:
    """Resolve and validate the baseline minutes per automatically processed job."""
    if minutes is None:
        raw_env = os.getenv("MANUAL_MINUTES_PER_LISTING", "").strip()
        if not raw_env:
            return DEFAULT_MANUAL_MINUTES_PER_LISTING
        try:
            resolved = float(raw_env)
        except ValueError as exc:
            raise ValueError(
                "MANUAL_MINUTES_PER_LISTING must be a non-negative number."
            ) from exc
    else:
        if isinstance(minutes, bool) or not isinstance(minutes, (int, float)):
            raise ValueError(
                "manual_minutes_per_listing must be a non-negative number."
            )
        resolved = float(minutes)

    if resolved < 0 or pd.isna(resolved):
        raise ValueError("manual_minutes_per_listing must be >= 0.")
    return resolved


def _count_non_empty_lists(series: pd.Series) -> int:
    """Count rows where a list-valued Series cell contains at least one item."""
    return sum(
        1 for item in series if isinstance(item, list) and len(item) > 0
    )


def _skipped_classification_record() -> dict[str, Any]:
    """Build a classification record for listings skipped prior to Gemini."""
    return {
        "job_category": None,
        "secondary_categories": [],
        "required_skills": [],
        "experience_level": None,
        "work_mode": None,
        "confidence_score": None,
        "classification_reason": "Skipped: listing already invalid or confirmed duplicate.",
        "classification_status": "skipped",
    }


def classify_eligible_jobs(
    df: pd.DataFrame,
    *,
    client: Any | None = None,
    model: str | None = None,
    confidence_threshold: float | None = None,
) -> tuple[pd.DataFrame, int, int]:
    """Send only non-rejected listings to Gemini and merge results by row position.

    Listings with ``validation_status == "invalid"`` or
    ``duplicate_status == "duplicate"`` are skipped without calling Gemini.
    Possible duplicates and listings with validation warnings remain eligible.
    Positional indexing preserves original row order, values, and custom or
    duplicate DataFrame index labels.

    Args:
        df: Deduplicated job listings DataFrame.
        client: Optional pre-configured or mocked GenAI client.
        model: Optional Gemini model identifier override.
        confidence_threshold: Optional confidence threshold override in ``[0, 1]``.

    Returns:
        Tuple of ``(classified_df, attempt_count, skipped_count)``.
    """
    result = df.copy()
    total_rows = len(result)

    if total_rows == 0:
        for col in CLASSIFICATION_COLUMNS:
            result[col] = pd.Series([], index=result.index, dtype=object)
        return result, 0, 0

    is_invalid = (
        result["validation_status"] == "invalid"
        if "validation_status" in result.columns
        else pd.Series(False, index=result.index)
    )
    is_confirmed_dup = (
        result["duplicate_status"] == "duplicate"
        if "duplicate_status" in result.columns
        else pd.Series(False, index=result.index)
    )

    skip_mask = (is_invalid | is_confirmed_dup).to_numpy(dtype=bool)
    eligible_positions = [pos for pos, skip in enumerate(skip_mask) if not skip]

    attempt_count = len(eligible_positions)
    skipped_count = total_rows - attempt_count

    merged_rows: list[dict[str, Any]] = [
        _skipped_classification_record() for _ in range(total_rows)
    ]

    if eligible_positions:
        # Reset index on the eligible slice so duplicate index labels cannot collide.
        eligible_df = result.iloc[eligible_positions].reset_index(drop=True)
        classified_subset = classify_jobs(
            eligible_df,
            client=client,
            model=model,
            confidence_threshold=confidence_threshold,
        )
        subset_records = classified_subset[list(CLASSIFICATION_COLUMNS)].to_dict(
            orient="records"
        )
        for pos, cls_record in zip(eligible_positions, subset_records):
            merged_rows[pos] = cls_record

    for col in CLASSIFICATION_COLUMNS:
        result[col] = [row[col] for row in merged_rows]

    return result, attempt_count, skipped_count


def build_execution_report(
    reviewed_df: pd.DataFrame,
    *,
    input_file: str | Path,
    total_input_records: int,
    duration_seconds: float,
    run_status: str,
    manual_minutes_per_listing: float = DEFAULT_MANUAL_MINUTES_PER_LISTING,
    api_key_configured: bool = True,
    classification_attempt_count: int | None = None,
    classification_skipped_count: int | None = None,
    error_message: str | None = None,
) -> dict[str, Any]:
    """Build a structured, secret-free execution report dictionary."""
    total_processed = len(reviewed_df)

    if total_processed > 0 and "review_status" in reviewed_df.columns:
        verified_count = int((reviewed_df["review_status"] == "verified").sum())
        needs_review_count = int(
            (reviewed_df["review_status"] == "needs_human_review").sum()
        )
        rejected_count = int((reviewed_df["review_status"] == "rejected").sum())
    else:
        verified_count = 0
        needs_review_count = 0
        rejected_count = 0

    confirmed_duplicates_count = (
        int((reviewed_df["duplicate_status"] == "duplicate").sum())
        if "duplicate_status" in reviewed_df.columns
        else 0
    )
    possible_duplicates_count = (
        int((reviewed_df["duplicate_status"] == "possible_duplicate").sum())
        if "duplicate_status" in reviewed_df.columns
        else 0
    )
    validation_error_count = (
        int((reviewed_df["validation_status"] == "invalid").sum())
        if "validation_status" in reviewed_df.columns
        else 0
    )
    validation_warning_count = (
        _count_non_empty_lists(reviewed_df["warnings"])
        if "warnings" in reviewed_df.columns
        else 0
    )
    classification_success_count = (
        int((reviewed_df["classification_status"] == "classified").sum())
        if "classification_status" in reviewed_df.columns
        else 0
    )
    classification_needs_review_count = (
        int((reviewed_df["classification_status"] == "needs_review").sum())
        if "classification_status" in reviewed_df.columns
        else 0
    )
    classification_failure_count = (
        int((reviewed_df["classification_status"] == "failed").sum())
        if "classification_status" in reviewed_df.columns
        else 0
    )
    derived_skipped = (
        int((reviewed_df["classification_status"] == "skipped").sum())
        if "classification_status" in reviewed_df.columns
        else 0
    )
    resolved_skipped_count = (
        classification_skipped_count
        if classification_skipped_count is not None
        else derived_skipped
    )
    resolved_attempt_count = (
        classification_attempt_count
        if classification_attempt_count is not None
        else (
            classification_success_count
            + classification_needs_review_count
            + classification_failure_count
        )
    )

    auto_processed_count = verified_count + rejected_count
    estimated_minutes_saved = round(
        auto_processed_count * manual_minutes_per_listing,
        2,
    )

    report: dict[str, Any] = {
        "run_timestamp": datetime.now(timezone.utc).isoformat(),
        "run_status": run_status,
        "input_file": str(input_file),
        "total_input_records": int(total_input_records),
        "total_processed_records": int(total_processed),
        "verified_count": verified_count,
        "needs_human_review_count": needs_review_count,
        "rejected_count": rejected_count,
        "confirmed_duplicates_count": confirmed_duplicates_count,
        "possible_duplicates_count": possible_duplicates_count,
        "validation_error_count": validation_error_count,
        "validation_warning_count": validation_warning_count,
        "classification_attempt_count": resolved_attempt_count,
        "classification_skipped_count": resolved_skipped_count,
        "classification_success_count": classification_success_count,
        "classification_needs_review_count": classification_needs_review_count,
        "classification_failure_count": classification_failure_count,
        "processing_duration_seconds": round(duration_seconds, 4),
        "api_key_configured": api_key_configured,
        "estimated_manual_screening_time_saved": {
            "is_estimate": True,
            "note": "Estimate only, not measured productivity.",
            "baseline_minutes_per_listing": manual_minutes_per_listing,
            "automatically_processed_count": auto_processed_count,
            "excluded_human_review_count": needs_review_count,
            "estimated_minutes_saved": estimated_minutes_saved,
            "formula": "(verified_count + rejected_count) * baseline_minutes_per_listing",
        },
    }

    if error_message:
        report["error"] = error_message

    return report


def write_execution_report(
    report: dict[str, Any],
    output_dir: str | Path,
) -> Path:
    """Write ``execution_report.json`` to ``output_dir`` using UTF-8 encoding."""
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    report_path = target_dir / EXECUTION_REPORT_FILENAME
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report_path


def _try_write_failure_report(
    *,
    input_file: str | Path,
    output_dir: str | Path,
    total_input_records: int,
    start_time: float,
    manual_minutes: float,
    api_key_configured: bool,
    error_message: str,
) -> None:
    """Best-effort attempt to record a failed execution report without masking errors."""
    failure_report = build_execution_report(
        pd.DataFrame(),
        input_file=input_file,
        total_input_records=total_input_records,
        duration_seconds=time.perf_counter() - start_time,
        run_status="failed",
        manual_minutes_per_listing=manual_minutes,
        api_key_configured=api_key_configured,
        classification_attempt_count=0,
        classification_skipped_count=0,
        error_message=error_message,
    )
    try:
        write_execution_report(failure_report, output_dir)
    except OSError as report_exc:
        logger.warning("Unable to write failure execution report: %s", report_exc)


def run_pipeline(
    input_file: str | Path,
    output_dir: str | Path,
    *,
    client: Any | None = None,
    model: str | None = None,
    confidence_threshold: float | None = None,
    manual_minutes_per_listing: float | None = None,
) -> dict[str, Any]:
    """Execute the complete Job-Feed-Auditor-HIL pipeline from CSV to outputs.

    Stages executed in order:
        1. Load raw CSV via :func:`src.ingestion.load_jobs_csv`.
        2. Normalize salary and experience via :func:`src.normalizer.normalize_jobs`.
        3. Validate fields and URLs via :func:`src.validator.validate_jobs`.
        4. Detect duplicates via :func:`src.deduplicator.detect_duplicates`.
        5. Skip already-rejected rows and classify eligible listings via
           :func:`classify_eligible_jobs`.
        6. Route records for HIL review via :func:`src.review.route_for_review`.
        7. Export CSV buckets via :func:`src.review.export_review_outputs`.
        8. Write ``execution_report.json`` via :func:`write_execution_report`.

    Args:
        input_file: Path to input CSV job feed.
        output_dir: Directory where CSV buckets and JSON report are written.
        client: Optional pre-configured or mocked GenAI client.
        model: Optional Gemini model identifier override.
        confidence_threshold: Optional confidence threshold override in ``[0, 1]``.
        manual_minutes_per_listing: Baseline minutes per auto-processed listing.

    Returns:
        Dictionary containing ``report``, ``output_files``, ``report_path``,
        and ``reviewed_df``.
    """
    start_time = time.perf_counter()
    baseline_minutes = resolve_manual_minutes_per_listing(manual_minutes_per_listing)
    api_key_configured = bool(
        client is not None or os.getenv("GEMINI_API_KEY", "").strip()
    )

    if not api_key_configured:
        logger.warning(
            "GEMINI_API_KEY is not set; eligible listings will fail AI "
            "classification and route to human review."
        )

    total_input_records = 0

    try:
        raw_df = load_jobs_csv(input_file)
        total_input_records = len(raw_df)

        normalized_df = normalize_jobs(raw_df)
        validated_df = validate_jobs(normalized_df)
        deduplicated_df = detect_duplicates(validated_df)
        classified_df, attempt_count, skipped_count = classify_eligible_jobs(
            deduplicated_df,
            client=client,
            model=model,
            confidence_threshold=confidence_threshold,
        )
        reviewed_df = route_for_review(classified_df)

        if len(reviewed_df) != total_input_records:
            raise RuntimeError(
                f"Record count mismatch: input={total_input_records}, "
                f"reviewed={len(reviewed_df)}"
            )

        output_files = export_review_outputs(reviewed_df, output_dir)
    except Exception as exc:
        _try_write_failure_report(
            input_file=input_file,
            output_dir=output_dir,
            total_input_records=total_input_records,
            start_time=start_time,
            manual_minutes=baseline_minutes,
            api_key_configured=api_key_configured,
            error_message=f"{type(exc).__name__}: {exc}",
        )
        raise

    duration = time.perf_counter() - start_time
    has_ai_failures = (
        "classification_status" in reviewed_df.columns
        and (reviewed_df["classification_status"] == "failed").any()
    )
    missing_key_on_eligible = not api_key_configured and attempt_count > 0
    run_status = (
        "completed_with_warnings"
        if (has_ai_failures or missing_key_on_eligible)
        else "success"
    )

    report = build_execution_report(
        reviewed_df,
        input_file=input_file,
        total_input_records=total_input_records,
        duration_seconds=duration,
        run_status=run_status,
        manual_minutes_per_listing=baseline_minutes,
        api_key_configured=api_key_configured,
        classification_attempt_count=attempt_count,
        classification_skipped_count=skipped_count,
    )
    report_path = write_execution_report(report, output_dir)

    return {
        "report": report,
        "output_files": output_files,
        "report_path": report_path,
        "reviewed_df": reviewed_df,
    }
