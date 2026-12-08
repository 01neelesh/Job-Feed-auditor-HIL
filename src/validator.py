"""Deterministic validation rules for job feed listings."""

from collections.abc import Mapping
import re
from typing import Any
from urllib.parse import urlparse

import pandas as pd

REQUIRED_FIELDS: tuple[str, ...] = (
    "job_id",
    "title",
    "company",
    "description",
    "apply_url",
    "source",
)

OPTIONAL_WARNING_FIELDS: tuple[str, ...] = (
    "salary",
    "experience",
)

ALLOWED_URL_SCHEMES: tuple[str, ...] = ("http", "https")

SUSPICIOUS_PHRASES: tuple[str, ...] = (
    "registration fee",
    "pay to apply",
    "security deposit",
    "guaranteed job",
    "processing fee",
    "training fee",
    "upfront payment",
    "refundable deposit",
)

SUSPICIOUS_TEXT_FIELDS: tuple[str, ...] = (
    "title",
    "company",
    "description",
)

VALIDATION_COLUMNS: tuple[str, ...] = (
    "validation_status",
    "errors",
    "warnings",
    "suspicious_indicators",
)

_HOST_RE = re.compile(r"^(?:[a-z0-9-]+(?:\.[a-z0-9-]+)+|localhost|\[[0-9a-f:]+\])$", re.IGNORECASE)

_SUSPICIOUS_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (phrase, re.compile(rf"\b{re.escape(phrase)}\b", re.IGNORECASE))
    for phrase in SUSPICIOUS_PHRASES
)


def _is_missing(value: Any) -> bool:
    """Return True when a field value is None, NaN, or blank text."""
    if value is None:
        return True
    if isinstance(value, float) and pd.isna(value):
        return True
    try:
        if pd.isna(value):
            return True
    except (TypeError, ValueError):
        pass
    return str(value).strip() == ""


def validate_apply_url(url: Any) -> str | None:
    """Validate an application URL syntactically without making network calls.

    Accepts only syntactically valid HTTP and HTTPS URLs with a non-empty host.

    Args:
        url: Raw ``apply_url`` value from a job listing.

    Returns:
        An error message string if invalid, or ``None`` if valid.
    """
    if _is_missing(url):
        return "Invalid apply_url: URL is empty"

    cleaned = str(url).strip()
    if any(ch.isspace() for ch in cleaned):
        return "Invalid apply_url: URL must not contain whitespace"

    parsed = urlparse(cleaned)
    scheme = parsed.scheme.lower()

    if not scheme:
        return "Invalid apply_url: missing URL scheme (expected http or https)"

    if scheme not in ALLOWED_URL_SCHEMES:
        return (
            f"Invalid apply_url: unsupported scheme '{scheme}' "
            "(expected http or https)"
        )

    try:
        port = parsed.port
    except ValueError:
        return "Invalid apply_url: invalid port in URL"

    if port is not None and not (1 <= port <= 65535):
        return "Invalid apply_url: port out of valid range (1-65535)"

    host = parsed.hostname
    if not host or not _HOST_RE.fullmatch(host):
        return "Invalid apply_url: malformed or missing hostname"

    return None


def detect_suspicious_indicators(job: Mapping[str, Any] | pd.Series) -> list[str]:
    """Identify suspicious phrases across relevant listing text fields.

    Matches phrases case-insensitively across ``title``, ``company``, and
    ``description`` so flagged listings can be routed for human review rather
    than automatically marked fraudulent.

    Args:
        job: A single job listing as a mapping or Pandas Series.

    Returns:
        Ordered list of unique suspicious phrases detected in the listing.
    """
    text_parts = [
        str(job.get(field))
        for field in SUSPICIOUS_TEXT_FIELDS
        if not _is_missing(job.get(field))
    ]
    if not text_parts:
        return []

    combined_text = " ".join(" ".join(text_parts).split())
    return [
        phrase
        for phrase, pattern in _SUSPICIOUS_PATTERNS
        if pattern.search(combined_text)
    ]


def _determine_validation_status(
    errors: list[str],
    warnings: list[str],
    suspicious_indicators: list[str],
) -> str:
    """Compute overall validation status from errors, warnings, and indicators."""
    if errors:
        return "invalid"
    if suspicious_indicators:
        return "needs_review"
    if warnings:
        return "warning"
    return "valid"


def validate_job(job: Mapping[str, Any] | pd.Series) -> dict[str, Any]:
    """Validate a single job listing using deterministic rule checks.

    Precedence of ``validation_status``:
        1. ``invalid`` — missing required fields or invalid/unsupported ``apply_url``.
        2. ``needs_review`` — suspicious indicators found (and no errors).
        3. ``warning`` — optional field warnings (e.g. missing salary/experience)
           with no errors or suspicious indicators.
        4. ``valid`` — all checks passed without warnings or suspicious indicators.

    Args:
        job: A job listing represented as a dictionary/mapping or Pandas Series.

    Returns:
        Dictionary containing ``validation_status``, ``errors``, ``warnings``,
        and ``suspicious_indicators``.

    Raises:
        TypeError: If ``job`` is not a mapping or Pandas Series.
    """
    if not isinstance(job, (Mapping, pd.Series)):
        raise TypeError(
            f"Expected job to be a mapping or pandas Series, got {type(job).__name__}"
        )

    errors: list[str] = []
    warnings: list[str] = []

    for field in REQUIRED_FIELDS:
        if _is_missing(job.get(field)):
            errors.append(f"Missing required field: {field}")

    raw_url = job.get("apply_url")
    if not _is_missing(raw_url):
        url_error = validate_apply_url(raw_url)
        if url_error is not None:
            errors.append(url_error)

    for field in OPTIONAL_WARNING_FIELDS:
        if _is_missing(job.get(field)):
            warnings.append(f"Missing optional field: {field}")

    suspicious_indicators = detect_suspicious_indicators(job)
    status = _determine_validation_status(errors, warnings, suspicious_indicators)

    return {
        "validation_status": status,
        "errors": errors,
        "warnings": warnings,
        "suspicious_indicators": suspicious_indicators,
    }


def validate_jobs(df: pd.DataFrame) -> pd.DataFrame:
    """Validate all listings in a DataFrame and return a copy with results.

    All original columns and values are preserved without mutating the input
    DataFrame.

    Args:
        df: Job listings DataFrame.

    Returns:
        A new DataFrame containing all original columns plus
        ``validation_status``, ``errors``, ``warnings``, and
        ``suspicious_indicators``.

    Raises:
        TypeError: If ``df`` is not a Pandas DataFrame.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            f"Expected df to be a pandas DataFrame, got {type(df).__name__}"
        )

    result = df.copy()

    if result.empty:
        validation_df = pd.DataFrame(columns=VALIDATION_COLUMNS, index=result.index)
        return pd.concat([result, validation_df], axis=1)

    validation_records = [
        validate_job(row) for row in result.to_dict(orient="records")
    ]
    validation_df = pd.DataFrame(
        validation_records,
        columns=VALIDATION_COLUMNS,
        index=result.index,
    )

    return pd.concat([result, validation_df], axis=1)
