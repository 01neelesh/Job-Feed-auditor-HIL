"""Deterministic duplicate detection for job feed listings."""

from typing import Any
from urllib.parse import urlsplit, urlunsplit

import pandas as pd

DUPLICATE_COLUMNS: tuple[str, ...] = (
    "duplicate_status",
    "duplicate_group_id",
    "duplicate_of_row",
    "duplicate_reason",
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


def normalize_duplicate_text(value: Any) -> str:
    """Normalize text for case- and whitespace-insensitive duplicate comparisons.

    Collapses consecutive internal whitespace into single spaces, strips outer
    whitespace, and lowercases the text. Missing or blank values return ``""``.

    Args:
        value: Raw field value (e.g. ``job_id``, ``title``, or ``company``).

    Returns:
        Normalized lowercase string, or ``""`` when missing/blank.
    """
    if _is_missing(value):
        return ""
    return " ".join(str(value).split()).lower()


def normalize_job_url(value: Any) -> str:
    """Normalize an application URL for deterministic duplicate matching.

    Strips whitespace, lowercases scheme and host (netloc), removes URL
    fragments, normalizes trailing slashes on the path, and preserves query
    parameters. Blank or syntactically incomplete URLs (missing scheme or host)
    return ``""`` so they are ignored during URL matching.

    Args:
        value: Raw ``apply_url`` value.

    Returns:
        Canonicalized URL string, or ``""`` when empty or missing scheme/host.
    """
    if _is_missing(value):
        return ""

    cleaned = str(value).strip()
    if not cleaned or any(ch.isspace() for ch in cleaned):
        return ""

    try:
        parsed = urlsplit(cleaned)
    except ValueError:
        return ""

    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()
    if not scheme or not netloc:
        return ""

    path = parsed.path.rstrip("/")
    query = parsed.query
    return urlunsplit((scheme, netloc, path, query, ""))


def _resolve_confirmed_root(confirmed_root: dict[int, int], row_pos: int) -> int:
    """Follow confirmed-duplicate links to find the primary record position."""
    current = row_pos
    while confirmed_root.get(current, current) != current:
        current = confirmed_root[current]
    return current


def detect_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Identify duplicate and possible duplicate job listings deterministically.

    Preserves all rows, original columns, values, row order, and DataFrame
    index without deleting or merging records. Uses O(1) hash-map lookups per
    row across three rules:
        1. Exact normalized ``job_id`` match -> ``duplicate`` (``same_job_id``).
        2. Exact normalized ``apply_url`` match -> ``duplicate`` (``same_apply_url``).
        3. Exact normalized ``title`` + ``company`` match (when both are present)
           without a strong ID/URL match -> ``possible_duplicate``
           (``same_title_company``).

    Duplicate group behaviour:
        - The first occurrence (primary listing) keeps ``duplicate_status == "unique"``
          and ``duplicate_of_row == None``, remaining eligible for verification.
        - Confirmed duplicates are marked ``duplicate_status == "duplicate"`` (and
          routed to rejected output downstream).
        - Both the primary listing and its matched records carry the same
          ``duplicate_group_id`` for audit traceability.
        - ``duplicate_of_row`` holds the zero-based position of the primary record
          in the input; a blank/null value means the record is not a duplicate of
          an earlier row (either unique or the primary record of a group).

    Args:
        df: Job listings DataFrame.

    Returns:
        A copy of ``df`` with ``duplicate_status``, ``duplicate_group_id``,
        ``duplicate_of_row``, and ``duplicate_reason`` appended.

    Raises:
        TypeError: If ``df`` is not a Pandas DataFrame.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            f"Expected df to be a pandas DataFrame, got {type(df).__name__}"
        )

    result = df.copy()

    if result.empty:
        empty_dup_df = pd.DataFrame(columns=DUPLICATE_COLUMNS, index=result.index)
        return pd.concat([result, empty_dup_df], axis=1)

    seen_job_ids: dict[str, int] = {}
    seen_urls: dict[str, int] = {}
    seen_title_companies: dict[tuple[str, str], int] = {}
    confirmed_root: dict[int, int] = {}

    records = result.to_dict(orient="records")
    row_statuses: list[str] = []
    row_primary_of: list[int | None] = []
    row_reasons: list[str | None] = []
    group_root: dict[int, int] = {}
    matched_group_roots: set[int] = set()

    for idx, row in enumerate(records):
        job_id_key = normalize_duplicate_text(row.get("job_id"))
        url_key = normalize_job_url(row.get("apply_url"))
        title_key = normalize_duplicate_text(row.get("title"))
        company_key = normalize_duplicate_text(row.get("company"))
        tc_key = (title_key, company_key) if (title_key and company_key) else None

        id_match = seen_job_ids.get(job_id_key) if job_id_key else None
        url_match = seen_urls.get(url_key) if url_key else None
        tc_match = seen_title_companies.get(tc_key) if tc_key is not None else None

        reasons: list[str] = []
        if id_match is not None:
            reasons.append("same_job_id")
        if url_match is not None:
            reasons.append("same_apply_url")
        if tc_match is not None:
            reasons.append("same_title_company")

        strong_matches = [
            _resolve_confirmed_root(confirmed_root, match_idx)
            for match_idx in (id_match, url_match)
            if match_idx is not None
        ]

        if strong_matches:
            primary_idx = min(strong_matches)
            confirmed_root[idx] = primary_idx
            cluster_root = _resolve_confirmed_root(group_root, primary_idx)
            group_root[idx] = cluster_root
            row_statuses.append("duplicate")
            row_primary_of.append(primary_idx)
            row_reasons.append(", ".join(reasons))
            matched_group_roots.add(cluster_root)
        elif tc_match is not None:
            # Weak matches do not link confirmed_root so unrelated rows don't
            # transitively merge into a confirmed duplicate chain.
            confirmed_root[idx] = idx
            cluster_root = _resolve_confirmed_root(group_root, tc_match)
            group_root[idx] = cluster_root
            row_statuses.append("possible_duplicate")
            row_primary_of.append(tc_match)
            row_reasons.append(", ".join(reasons))
            matched_group_roots.add(cluster_root)
        else:
            confirmed_root[idx] = idx
            group_root[idx] = idx
            row_statuses.append("unique")
            row_primary_of.append(None)
            row_reasons.append(None)

        if job_id_key and job_id_key not in seen_job_ids:
            seen_job_ids[job_id_key] = idx
        if url_key and url_key not in seen_urls:
            seen_urls[url_key] = idx
        if tc_key is not None and tc_key not in seen_title_companies:
            seen_title_companies[tc_key] = idx

    # Assign deterministic group IDs in ascending order of cluster root position.
    root_to_group: dict[int, str] = {
        root_idx: f"DUP-{group_num:04d}"
        for group_num, root_idx in enumerate(sorted(matched_group_roots), start=1)
    }

    row_group_ids: list[str | None] = [
        root_to_group[group_root[idx]]
        if group_root[idx] in root_to_group
        else None
        for idx in range(len(records))
    ]

    dup_df = pd.DataFrame(
        {
            "duplicate_status": pd.Series(row_statuses, index=result.index, dtype=object),
            "duplicate_group_id": pd.Series(row_group_ids, index=result.index, dtype=object),
            "duplicate_of_row": pd.Series(row_primary_of, index=result.index, dtype=object),
            "duplicate_reason": pd.Series(row_reasons, index=result.index, dtype=object),
        },
        index=result.index,
    )

    return pd.concat([result, dup_df], axis=1)
