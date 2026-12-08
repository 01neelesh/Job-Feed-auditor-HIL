"""Human-in-the-Loop (HIL) review routing and output splitting module."""

from collections.abc import Mapping
import json
from pathlib import Path
from typing import Any

import pandas as pd

REVIEW_STATUSES: tuple[str, ...] = (
    "verified",
    "needs_human_review",
    "rejected",
)

REVIEW_COLUMNS: tuple[str, ...] = (
    "review_status",
    "review_reason",
    "human_decision",
)

OUTPUT_FILENAMES: dict[str, str] = {
    "verified": "verified_jobs.csv",
    "needs_human_review": "needs_human_review.csv",
    "rejected": "rejected_jobs.csv",
}

_VALID_VALIDATION_PASS_STATUSES: frozenset[str] = frozenset({"valid", "warning"})


def _is_missing(value: Any) -> bool:
    """Return True when a scalar value is None, NaN, or blank text."""
    if value is None:
        return True
    if isinstance(value, (list, tuple, dict, set)):
        return len(value) == 0
    if isinstance(value, float) and pd.isna(value):
        return True
    try:
        if pd.isna(value):
            return True
    except (TypeError, ValueError):
        pass
    return str(value).strip() == ""


def _clean_text(value: Any) -> str:
    """Return stripped lowercase string or '' if missing."""
    if _is_missing(value):
        return ""
    return str(value).strip().lower()


def _format_list_detail(value: Any) -> str:
    """Format a list or string field concisely for inclusion in review_reason."""
    if isinstance(value, (list, tuple)):
        items = [str(item).strip() for item in value if not _is_missing(item)]
        return ", ".join(items)
    if _is_missing(value):
        return ""
    return str(value).strip()


def route_job_for_review(
    job: Mapping[str, Any] | pd.Series,
    *,
    check_salary_status: bool | None = None,
    check_experience_status: bool | None = None,
) -> dict[str, str]:
    """Deterministically route a single enriched job listing for HIL review.

    Precedence rules:
        1. ``rejected`` — ``validation_status == "invalid"`` or confirmed
           ``duplicate_status == "duplicate"`` (confirmed duplicates are
           rejected with an explicit duplicate reason, never labeled fraudulent).
        2. ``needs_human_review`` — ``validation_status == "needs_review"``,
           ``duplicate_status == "possible_duplicate"``,
           ``classification_status`` in ``{"needs_review", "failed"}``,
           missing/unknown required status values, or normalizer
           ``needs_review`` flags when those columns are present.
        3. ``verified`` — validated (``valid`` or ``warning``), ``unique``,
           successfully ``classified``, and free of unresolved review flags.

    Args:
        job: Enriched job record as a mapping or Pandas Series.
        check_salary_status: Whether to inspect ``salary_status`` if present.
        check_experience_status: Whether to inspect ``experience_status`` if present.
        check_job_category: Whether to verify ``job_category`` is non-empty when
            ``classification_status == "classified"``.

    Returns:
        Dictionary with ``review_status``, ``review_reason``, and
        ``human_decision`` (initially blank ``""``).

    Raises:
        TypeError: If ``job`` is not a mapping or Pandas Series.
    """
    if not isinstance(job, (Mapping, pd.Series)):
        raise TypeError(
            f"Expected job to be a mapping or pandas Series, got {type(job).__name__}"
        )

    use_salary = ("salary_status" in job) if check_salary_status is None else check_salary_status
    use_experience = (
        ("experience_status" in job)
        if check_experience_status is None
        else check_experience_status
    )

    validation_status = _clean_text(job.get("validation_status"))
    duplicate_status = _clean_text(job.get("duplicate_status"))
    classification_status = _clean_text(job.get("classification_status"))

    rejected_reasons: list[str] = []
    review_reasons: list[str] = []

    # 1. Validation status checks
    if validation_status == "invalid":
        err_detail = _format_list_detail(job.get("errors"))
        rejected_reasons.append(
            f"Validation invalid ({err_detail})" if err_detail else "Validation invalid"
        )
    elif validation_status == "needs_review":
        ind_detail = _format_list_detail(job.get("suspicious_indicators"))
        review_reasons.append(
            f"Suspicious indicators require human review ({ind_detail})"
            if ind_detail
            else "Validation flagged for human review"
        )
    elif validation_status not in _VALID_VALIDATION_PASS_STATUSES:
        review_reasons.append(
            "Missing or unknown validation_status"
            if not validation_status
            else f"Unsupported validation_status '{validation_status}'"
        )

    # 2. Duplicate status checks
    if duplicate_status == "duplicate":
        dup_detail = _format_list_detail(job.get("duplicate_reason"))
        primary_row = job.get("duplicate_of_row")
        parts: list[str] = []
        if dup_detail:
            parts.append(dup_detail)
        if not _is_missing(primary_row):
            try:
                parts.append(f"duplicate of row {int(primary_row)}")
            except (TypeError, ValueError):
                parts.append(f"duplicate of row {primary_row}")
        suffix = f" ({'; '.join(parts)})" if parts else ""
        rejected_reasons.append(f"Confirmed duplicate{suffix}")
    elif duplicate_status == "possible_duplicate":
        dup_detail = _format_list_detail(job.get("duplicate_reason"))
        review_reasons.append(
            f"Possible duplicate requires human review ({dup_detail})"
            if dup_detail
            else "Possible duplicate requires human review"
        )
    elif duplicate_status != "unique":
        review_reasons.append(
            "Missing or unknown duplicate_status"
            if not duplicate_status
            else f"Unsupported duplicate_status '{duplicate_status}'"
        )

    # 3. AI classification status checks
    if classification_status == "needs_review":
        cls_detail = _format_list_detail(job.get("classification_reason"))
        review_reasons.append(
            f"AI classification needs review ({cls_detail})"
            if cls_detail
            else "AI classification needs review"
        )
    elif classification_status == "failed":
        cls_detail = _format_list_detail(job.get("classification_reason"))
        review_reasons.append(
            f"AI classification failed ({cls_detail})"
            if cls_detail
            else "AI classification failed"
        )
    elif classification_status == "classified":
        if _is_missing(job.get("job_category")):
            review_reasons.append("Missing job_category on classified listing")
    elif classification_status == "skipped":
        # Intentionally skipped rows are normally already rejected; if not, require review.
        if not rejected_reasons:
            review_reasons.append("AI classification was skipped")
    else:
        review_reasons.append(
            "Missing or unknown classification_status"
            if not classification_status
            else f"Unsupported classification_status '{classification_status}'"
        )

    # 4. Optional normalizer ambiguity checks (when normalizer columns exist)
    if use_salary and _clean_text(job.get("salary_status")) == "needs_review":
        review_reasons.append("Salary format requires human review")

    if use_experience and _clean_text(job.get("experience_status")) == "needs_review":
        review_reasons.append("Experience format requires human review")

    # Apply precedence: rejected > needs_human_review > verified
    if rejected_reasons:
        combined = [*rejected_reasons, *review_reasons]
        return {
            "review_status": "rejected",
            "review_reason": "; ".join(combined),
            "human_decision": "",
        }

    if review_reasons:
        return {
            "review_status": "needs_human_review",
            "review_reason": "; ".join(review_reasons),
            "human_decision": "",
        }

    verified_reason = (
        "Passed automated checks (with optional field warnings)"
        if validation_status == "warning"
        else "Passed all automated checks"
    )
    return {
        "review_status": "verified",
        "review_reason": verified_reason,
        "human_decision": "",
    }


def route_for_review(df: pd.DataFrame) -> pd.DataFrame:
    """Evaluate all enriched listings and append HIL review routing columns.

    Preserves the original DataFrame, all original and enriched columns/values,
    row count, row order, and custom index.

    Args:
        df: Enriched job listings DataFrame.

    Returns:
        A copy of ``df`` with ``review_status``, ``review_reason``, and
        ``human_decision`` appended.

    Raises:
        TypeError: If ``df`` is not a Pandas DataFrame.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            f"Expected df to be a pandas DataFrame, got {type(df).__name__}"
        )

    result = df.copy()

    if result.empty:
        empty_review_df = pd.DataFrame(columns=REVIEW_COLUMNS, index=result.index)
        return pd.concat([result, empty_review_df], axis=1)

    has_salary_status = "salary_status" in result.columns
    has_experience_status = "experience_status" in result.columns

    review_records = [
        route_job_for_review(
            row,
            check_salary_status=has_salary_status,
            check_experience_status=has_experience_status,
        )
        for row in result.to_dict(orient="records")
    ]

    review_df = pd.DataFrame(
        review_records,
        columns=REVIEW_COLUMNS,
        index=result.index,
    )
    return pd.concat([result, review_df], axis=1)


def split_review_outputs(reviewed_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Split a reviewed DataFrame into verified, needs_human_review, and rejected.

    Preserves all columns, values, relative order, and original index in each
    bucket without dropping any records.

    Args:
        reviewed_df: DataFrame returned by :func:`route_for_review`.

    Returns:
        Dictionary keyed by ``"verified"``, ``"needs_human_review"``, and
        ``"rejected"``, each mapping to a DataFrame subset.

    Raises:
        TypeError: If ``reviewed_df`` is not a Pandas DataFrame.
        ValueError: If ``review_status`` column is missing.
    """
    if not isinstance(reviewed_df, pd.DataFrame):
        raise TypeError(
            f"Expected reviewed_df to be a pandas DataFrame, got {type(reviewed_df).__name__}"
        )
    if "review_status" not in reviewed_df.columns:
        raise ValueError("DataFrame is missing required 'review_status' column.")

    return {
        status: reviewed_df[reviewed_df["review_status"] == status].copy()
        for status in REVIEW_STATUSES
    }


def _serialize_cell_for_csv(value: Any) -> Any:
    """Serialize list/tuple/dict values as JSON strings for clean CSV export."""
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value, ensure_ascii=False)
    return value


def _coerce_nullable_int_series(series: pd.Series) -> pd.Series:
    """Convert numeric/object row-index series to Pandas nullable Int64 dtype.

    Ensures integer row indices (such as ``0``) export as ``0`` rather than
    ``0.0`` and missing values export as blank cells.
    """
    return pd.to_numeric(series, errors="coerce").astype("Int64")


def export_review_outputs(
    reviewed_df: pd.DataFrame,
    output_dir: str | Path,
) -> dict[str, Path]:
    """Export the three HIL review buckets to CSV files in ``output_dir``.

    Writes ``verified_jobs.csv``, ``needs_human_review.csv``, and
    ``rejected_jobs.csv`` using UTF-8 encoding without altering ``reviewed_df``.
    List-valued columns are serialized as JSON arrays and ``duplicate_of_row``
    is formatted with nullable integer ``Int64`` dtype on the exported copy.

    Args:
        reviewed_df: DataFrame returned by :func:`route_for_review`.
        output_dir: Target directory for the output CSV files.

    Returns:
        Dictionary mapping each review status to its written CSV ``Path``.
    """
    buckets = split_review_outputs(reviewed_df)
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    written_paths: dict[str, Path] = {}
    for status, filename in OUTPUT_FILENAMES.items():
        file_path = target_dir / filename
        export_df = buckets[status].copy()
        if not export_df.empty:
            if "duplicate_of_row" in export_df.columns:
                export_df["duplicate_of_row"] = _coerce_nullable_int_series(
                    export_df["duplicate_of_row"]
                )
            for col in export_df.columns:
                if export_df[col].dtype == object:
                    export_df[col] = export_df[col].map(_serialize_cell_for_csv)
        export_df.to_csv(file_path, index=False, encoding="utf-8")
        written_paths[status] = file_path

    return written_paths
