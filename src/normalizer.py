"""Normalize salary and experience fields in job feed listings."""

import re
from typing import Any

import pandas as pd

SALARY_COLUMNS: tuple[str, ...] = (
    "salary_min",
    "salary_max",
    "salary_currency",
    "salary_period",
    "salary_status",
)

EXPERIENCE_COLUMNS: tuple[str, ...] = (
    "experience_min_years",
    "experience_max_years",
    "experience_status",
)

_FOREIGN_CURRENCY_RE = re.compile(
    r"(?:\b(?:usd|eur|gbp|sgd|aud|cad|aed|jpy|chf)\b|[$€£¥])",
    re.IGNORECASE,
)

_LPA_RE = re.compile(
    r"^\s*(?:(?:inr|rs\.?|₹)\s*)?"
    r"(\d+(?:\.\d+)?)\s*"
    r"(?:(?:-|–|—|\bto\b)\s*(\d+(?:\.\d+)?))?\s*"
    r"(?:lpa|lakhs?\s*(?:per\s+annum|p\.?a\.?)?)\s*$",
    re.IGNORECASE,
)

_MONTHLY_INR_RE = re.compile(
    r"^\s*(?:(?:inr|rs\.?|₹)\s*)?"
    r"(\d+(?:\.\d+)?)\s*(k|thousand)?\s*"
    r"(?:(?:-|–|—|\bto\b)\s*(\d+(?:\.\d+)?)\s*(k|thousand)?)?\s*"
    r"(?:/\s*month|/\s*mo\b|per\s+month|monthly|p\.?m\.?)\s*$",
    re.IGNORECASE,
)

_EXP_FRESHER_RE = re.compile(r"^\s*freshers?\s*$", re.IGNORECASE)

_EXP_RANGE_RE = re.compile(
    r"^\s*(\d+(?:\.\d+)?)\s*(?:-|–|—|\bto\b)\s*(\d+(?:\.\d+)?)\s*(?:years?|yrs?)\s*$",
    re.IGNORECASE,
)

_EXP_OPEN_ENDED_RE = re.compile(
    r"^\s*(\d+(?:\.\d+)?)\s*(?:\+\s*(?:years?|yrs?)|(?:years?|yrs?)\s*\+)\s*$",
    re.IGNORECASE,
)

_EXP_SINGLE_RE = re.compile(
    r"^\s*(\d+(?:\.\d+)?)\s*(?:years?|yrs?)\s*$",
    re.IGNORECASE,
)


def _is_missing(value: Any) -> bool:
    """Return True when a cell value is None, NaN, or blank text."""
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


def _salary_result(
    salary_min: float | None,
    salary_max: float | None,
    currency: str | None,
    period: str | None,
    status: str,
) -> dict[str, Any]:
    """Build a standardized salary normalization result dictionary."""
    return {
        "salary_min": salary_min,
        "salary_max": salary_max,
        "salary_currency": currency,
        "salary_period": period,
        "salary_status": status,
    }


def _experience_result(
    min_years: float | None,
    max_years: float | None,
    status: str,
) -> dict[str, Any]:
    """Build a standardized experience normalization result dictionary."""
    return {
        "experience_min_years": min_years,
        "experience_max_years": max_years,
        "experience_status": status,
    }


def _scale_thousands(raw_number: str, unit: str | None) -> float:
    """Convert a numeric string to a float, scaling by 1000 for 'k'/'thousand'."""
    number = float(raw_number)
    if unit is not None and unit.lower() in {"k", "thousand"}:
        return number * 1000.0
    return number


def normalize_salary(value: Any) -> dict[str, Any]:
    """Extract normalized INR salary bounds, currency, period, and status.

    Supports annual LPA formats (e.g. ``10-14 LPA``, ``4.5-6 LPA``, ``12 LPA``)
    and monthly INR formats (e.g. ``15000/month``, ``25k/month``). Does not
    convert annual CTC to monthly values or silently treat foreign currencies
    as INR.

    Args:
        value: Raw salary field value from a job listing.

    Returns:
        Dictionary with keys ``salary_min``, ``salary_max``,
        ``salary_currency``, ``salary_period``, and ``salary_status``.
    """
    if _is_missing(value):
        return _salary_result(None, None, None, None, "missing")

    cleaned = str(value).replace(",", "").strip()

    if _FOREIGN_CURRENCY_RE.search(cleaned):
        return _salary_result(None, None, None, None, "needs_review")

    lpa_match = _LPA_RE.fullmatch(cleaned)
    if lpa_match:
        minimum = float(lpa_match.group(1))
        maximum = float(lpa_match.group(2)) if lpa_match.group(2) is not None else minimum
        if maximum < minimum:
            return _salary_result(None, None, None, None, "needs_review")
        return _salary_result(minimum, maximum, "INR", "annual", "normalized")

    monthly_match = _MONTHLY_INR_RE.fullmatch(cleaned)
    if monthly_match:
        min_raw, min_unit, max_raw, max_unit = monthly_match.groups()
        # Handle shorthand ranges like "20-25k/month" where 'k' applies to both bounds.
        if min_unit is None and max_unit is not None and float(min_raw) < 1000:
            min_unit = max_unit

        minimum = _scale_thousands(min_raw, min_unit)
        maximum = (
            _scale_thousands(max_raw, max_unit) if max_raw is not None else minimum
        )
        if maximum < minimum:
            return _salary_result(None, None, None, None, "needs_review")
        return _salary_result(minimum, maximum, "INR", "monthly", "normalized")

    return _salary_result(None, None, None, None, "needs_review")


def normalize_experience(value: Any) -> dict[str, Any]:
    """Extract normalized minimum and maximum experience in years.

    Supports ranges (e.g. ``2-4 years``), open-ended minimums (e.g. ``4+ years``),
    single values (e.g. ``2 years``), and ``Fresher``. Unsupported or ambiguous
    formats (such as months-only text) are flagged as ``needs_review``.

    Args:
        value: Raw experience field value from a job listing.

    Returns:
        Dictionary with keys ``experience_min_years``,
        ``experience_max_years``, and ``experience_status``.
    """
    if _is_missing(value):
        return _experience_result(None, None, "missing")

    cleaned = str(value).strip()

    if _EXP_FRESHER_RE.fullmatch(cleaned):
        return _experience_result(0.0, 0.0, "normalized")

    range_match = _EXP_RANGE_RE.fullmatch(cleaned)
    if range_match:
        minimum = float(range_match.group(1))
        maximum = float(range_match.group(2))
        if maximum < minimum:
            return _experience_result(None, None, "needs_review")
        return _experience_result(minimum, maximum, "normalized")

    open_ended_match = _EXP_OPEN_ENDED_RE.fullmatch(cleaned)
    if open_ended_match:
        minimum = float(open_ended_match.group(1))
        return _experience_result(minimum, None, "normalized")

    single_match = _EXP_SINGLE_RE.fullmatch(cleaned)
    if single_match:
        years = float(single_match.group(1))
        return _experience_result(years, years, "normalized")

    return _experience_result(None, None, "needs_review")


def normalize_jobs(df: pd.DataFrame) -> pd.DataFrame:
    """Return a new DataFrame with normalized salary and experience columns added.

    The input DataFrame and all original columns/values are preserved without
    in-place modification.

    Args:
        df: Job listings DataFrame containing ``salary`` and ``experience``
            columns.

    Returns:
        A new DataFrame containing all original columns plus normalized salary
        and experience columns.

    Raises:
        ValueError: If ``salary`` or ``experience`` columns are missing.
    """
    required = ("salary", "experience")
    missing_columns = [col for col in required if col not in df.columns]
    if missing_columns:
        missing_str = ", ".join(missing_columns)
        raise ValueError(
            f"DataFrame is missing required column(s) for normalization: {missing_str}"
        )

    result = df.copy()

    if result.empty:
        salary_df = pd.DataFrame(columns=SALARY_COLUMNS, index=result.index)
        experience_df = pd.DataFrame(columns=EXPERIENCE_COLUMNS, index=result.index)
        return pd.concat([result, salary_df, experience_df], axis=1)

    salary_records = result["salary"].apply(normalize_salary).tolist()
    experience_records = result["experience"].apply(normalize_experience).tolist()

    salary_df = pd.DataFrame(salary_records, columns=SALARY_COLUMNS, index=result.index)
    experience_df = pd.DataFrame(
        experience_records, columns=EXPERIENCE_COLUMNS, index=result.index
    )

    return pd.concat([result, salary_df, experience_df], axis=1)
