"""AI-assisted job classification module using the Google GenAI (Gemini) SDK."""

from collections.abc import Mapping
import json
import math
import os
from typing import Any

from google import genai
from google.genai import types
import pandas as pd
from pydantic import BaseModel, Field

JOB_CATEGORIES: tuple[str, ...] = (
    "Native Android",
    "AI Automation",
    "Development Sector",
    "Operations",
    "Other",
)

CLASSIFICATION_STATUSES: tuple[str, ...] = (
    "classified",
    "needs_review",
    "failed",
)

CLASSIFICATION_COLUMNS: tuple[str, ...] = (
    "job_category",
    "secondary_categories",
    "required_skills",
    "experience_level",
    "work_mode",
    "confidence_score",
    "classification_reason",
    "classification_status",
)

REQUIRED_RESPONSE_FIELDS: tuple[str, ...] = (
    "job_category",
    "confidence_score",
    "classification_reason",
)

DEFAULT_GEMINI_MODEL: str = "gemini-3.1-flash-lite"
DEFAULT_CONFIDENCE_THRESHOLD: float = 0.75

_SYSTEM_INSTRUCTION = (
    "You are a precise job-feed classification auditor. Classify each job "
    "listing into exactly one primary category from the five definitions below:\n"
    "- Native Android: Android app development, Kotlin, Java, Jetpack Compose, "
    "and Android-specific technologies.\n"
    "- AI Automation: LLM applications, AI agents, workflow automation, n8n, "
    "and related automation.\n"
    "- Development Sector: NGOs, nonprofits, CSR, social impact, rural "
    "development, public policy, and international development.\n"
    "- Operations: programme operations, business operations, administration, "
    "coordination, and support.\n"
    "- Other: general software engineering, web development, QA, data "
    "engineering, and roles that do not fit the other categories.\n\n"
    "Important classification rules:\n"
    "- Do not interpret the word 'development' alone as Development Sector.\n"
    "- General software engineering and web development must not be classified "
    "as Development Sector merely because they involve software development.\n"
    "- Return valid JSON matching the requested schema. Never fabricate details "
    "absent from the listing; leave optional fields null or empty when "
    "unspecified, and provide a model-reported heuristic confidence_score "
    "between 0.0 and 1.0."
)


class JobClassificationSchema(BaseModel):
    """Pydantic schema passed to Gemini for structured JSON responses."""

    job_category: str = Field(
        description=(
            "Primary category: one of 'Native Android', 'AI Automation', "
            "'Development Sector', 'Operations', or 'Other'."
        )
    )
    secondary_categories: list[str] = Field(
        default_factory=list,
        description="Optional secondary categories from the same 5 allowed categories.",
    )
    required_skills: list[str] = Field(
        default_factory=list,
        description="Optional list of key technical or domain skills extracted from the listing.",
    )
    experience_level: str | None = Field(
        default=None,
        description="Optional seniority level (e.g. Intern, Entry, Mid, Senior), or null if unspecified.",
    )
    work_mode: str | None = Field(
        default=None,
        description="Optional work arrangement (e.g. Remote, Hybrid, Onsite), or null if unspecified.",
    )
    confidence_score: float = Field(
        ge=0.0,
        le=1.0,
        description=(
            "Model-reported heuristic confidence score between 0.0 and 1.0 "
            "(not a statistically calibrated probability)."
        ),
    )
    classification_reason: str = Field(
        description="Concise justification grounded in the job title, description, company, and skills."
    )


def _is_missing(value: Any) -> bool:
    """Return True when a value is None, NaN, or blank text."""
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


def _classification_result(
    *,
    job_category: str | None,
    secondary_categories: list[str],
    required_skills: list[str],
    experience_level: str | None,
    work_mode: str | None,
    confidence_score: float | None,
    classification_reason: str,
    classification_status: str,
) -> dict[str, Any]:
    """Build a standardized classification result dictionary."""
    return {
        "job_category": job_category,
        "secondary_categories": secondary_categories,
        "required_skills": required_skills,
        "experience_level": experience_level,
        "work_mode": work_mode,
        "confidence_score": confidence_score,
        "classification_reason": classification_reason,
        "classification_status": classification_status,
    }


def _failed_result(reason: str) -> dict[str, Any]:
    """Return an empty failed classification without inventing category labels."""
    return _classification_result(
        job_category=None,
        secondary_categories=[],
        required_skills=[],
        experience_level=None,
        work_mode=None,
        confidence_score=None,
        classification_reason=reason,
        classification_status="failed",
    )


def get_gemini_model(model: str | None = None) -> str:
    """Resolve the Gemini model identifier from argument or GEMINI_MODEL env var."""
    if model is not None:
        cleaned = model.strip()
        if not cleaned:
            raise ValueError("Model identifier must not be empty.")
        return cleaned

    env_model = os.getenv("GEMINI_MODEL", "").strip()
    return env_model or DEFAULT_GEMINI_MODEL


def get_confidence_threshold(threshold: float | None = None) -> float:
    """Resolve and validate the confidence threshold in [0.0, 1.0]."""
    if threshold is None:
        env_raw = os.getenv("CLASSIFICATION_CONFIDENCE_THRESHOLD", "").strip()
        if not env_raw:
            return DEFAULT_CONFIDENCE_THRESHOLD
        try:
            resolved = float(env_raw)
        except ValueError as exc:
            raise ValueError(
                "CLASSIFICATION_CONFIDENCE_THRESHOLD must be a float between 0 and 1."
            ) from exc
    else:
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
            raise ValueError("Confidence threshold must be a float between 0 and 1.")
        resolved = float(threshold)

    if not math.isfinite(resolved) or not (0.0 <= resolved <= 1.0):
        raise ValueError("Confidence threshold must be between 0.0 and 1.0.")
    return resolved


def create_gemini_client(api_key: str | None = None) -> genai.Client:
    """Create a Google GenAI client using GEMINI_API_KEY without logging secrets.

    Args:
        api_key: Optional explicit API key override. If omitted, reads
            ``GEMINI_API_KEY`` from the environment.

    Returns:
        Configured ``google.genai.Client`` instance.

    Raises:
        ValueError: If no non-empty API key is available.
    """
    resolved_key = (
        api_key.strip() if api_key is not None else os.getenv("GEMINI_API_KEY", "").strip()
    )
    if not resolved_key:
        raise ValueError("GEMINI_API_KEY environment variable is not set.")

    return genai.Client(api_key=resolved_key)


def build_classification_prompt(job: Mapping[str, Any] | pd.Series) -> str:
    """Build the structured classification prompt for a single job listing."""
    title = "" if _is_missing(job.get("title")) else str(job.get("title")).strip()
    company = "" if _is_missing(job.get("company")) else str(job.get("company")).strip()
    description = (
        "" if _is_missing(job.get("description")) else str(job.get("description")).strip()
    )
    skills = "" if _is_missing(job.get("skills")) else str(job.get("skills")).strip()
    if not skills and not _is_missing(job.get("required_skills")):
        skills = str(job.get("required_skills")).strip()

    return (
        "Classify the following job listing into one primary category from: "
        f"{', '.join(JOB_CATEGORIES)}.\n"
        "Provide optional secondary_categories from the same list, "
        "required_skills, experience_level, work_mode, confidence_score (0 to 1), "
        "and classification_reason.\n\n"
        f"Title: {title or 'N/A'}\n"
        f"Company: {company or 'N/A'}\n"
        f"Skills: {skills or 'N/A'}\n"
        f"Description: {description or 'N/A'}"
    )


def _call_gemini_api(prompt: str, client: Any, model: str) -> str:
    """Invoke the Gemini generate_content API with structured JSON output."""
    config = types.GenerateContentConfig(
        system_instruction=_SYSTEM_INSTRUCTION,
        temperature=0.1,
        response_mime_type="application/json",
        response_schema=JobClassificationSchema,
    )
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=config,
    )
    text = getattr(response, "text", None)
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Gemini API returned an empty response.")
    return text


def parse_and_validate_response(
    raw_response: str,
    *,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> dict[str, Any]:
    """Parse and strictly validate a Gemini JSON response against the contract.

    Rejects malformed JSON, missing fields, invalid category names, invalid
    types, or out-of-range confidence scores. Never invents classifications.
    """
    try:
        payload = json.loads(raw_response)
    except (TypeError, json.JSONDecodeError) as exc:
        return _failed_result(f"Invalid JSON from Gemini response ({type(exc).__name__}).")

    if not isinstance(payload, dict):
        return _failed_result("Invalid response schema: expected a JSON object.")

    missing_fields = [
        field for field in REQUIRED_RESPONSE_FIELDS if field not in payload
    ]
    if missing_fields:
        return _failed_result(
            f"Invalid response schema: missing field(s) {', '.join(missing_fields)}."
        )

    primary_category = payload["job_category"]
    if not isinstance(primary_category, str) or primary_category not in JOB_CATEGORIES:
        return _failed_result(
            "Invalid response schema: 'job_category' must be one of "
            f"{', '.join(JOB_CATEGORIES)}."
        )

    raw_secondary = payload.get("secondary_categories")
    if raw_secondary is None:
        raw_secondary = []
    if not isinstance(raw_secondary, list) or not all(
        isinstance(item, str) for item in raw_secondary
    ):
        return _failed_result(
            "Invalid response schema: 'secondary_categories' must be a list of strings."
        )
    invalid_secondary = [item for item in raw_secondary if item not in JOB_CATEGORIES]
    if invalid_secondary:
        return _failed_result(
            "Invalid response schema: unsupported secondary category "
            f"{', '.join(invalid_secondary)}."
        )
    secondary_categories: list[str] = []
    for item in raw_secondary:
        if item != primary_category and item not in secondary_categories:
            secondary_categories.append(item)

    raw_skills = payload.get("required_skills")
    if raw_skills is None:
        raw_skills = []
    if not isinstance(raw_skills, list) or not all(
        isinstance(skill, str) for skill in raw_skills
    ):
        return _failed_result(
            "Invalid response schema: 'required_skills' must be a list of strings."
        )
    required_skills = [skill.strip() for skill in raw_skills if skill.strip()]

    raw_experience = payload.get("experience_level")
    if raw_experience is not None and not isinstance(raw_experience, str):
        return _failed_result(
            "Invalid response schema: 'experience_level' must be a string or null."
        )
    experience_level = (
        raw_experience.strip()
        if isinstance(raw_experience, str) and raw_experience.strip()
        else None
    )

    raw_work_mode = payload.get("work_mode")
    if raw_work_mode is not None and not isinstance(raw_work_mode, str):
        return _failed_result(
            "Invalid response schema: 'work_mode' must be a string or null."
        )
    work_mode = (
        raw_work_mode.strip()
        if isinstance(raw_work_mode, str) and raw_work_mode.strip()
        else None
    )

    raw_confidence = payload["confidence_score"]
    if isinstance(raw_confidence, bool) or not isinstance(raw_confidence, (int, float)):
        return _failed_result(
            "Invalid response schema: 'confidence_score' must be a number between 0 and 1."
        )
    confidence_score = float(raw_confidence)
    if not math.isfinite(confidence_score) or not (0.0 <= confidence_score <= 1.0):
        return _failed_result(
            "Invalid response schema: 'confidence_score' must be between 0.0 and 1.0."
        )

    reason = payload["classification_reason"]
    if not isinstance(reason, str) or not reason.strip():
        return _failed_result(
            "Invalid response schema: 'classification_reason' must be a non-empty string."
        )

    # Threshold routes based on the model-reported score (not a calibrated probability).
    status = "classified" if confidence_score >= confidence_threshold else "needs_review"

    return _classification_result(
        job_category=primary_category,
        secondary_categories=secondary_categories,
        required_skills=required_skills,
        experience_level=experience_level,
        work_mode=work_mode,
        confidence_score=confidence_score,
        classification_reason=reason.strip(),
        classification_status=status,
    )


def classify_job(
    job: Mapping[str, Any] | pd.Series,
    *,
    client: Any | None = None,
    model: str | None = None,
    confidence_threshold: float | None = None,
) -> dict[str, Any]:
    """Classify a single job listing using Gemini with structured JSON output.

    Routes listings with empty title and description directly to
    ``needs_review`` without calling the model, and never invents categories
    when the API key is missing, the API fails, or the response is invalid.

    Args:
        job: Single job listing as a mapping or Pandas Series.
        client: Optional pre-configured or mocked GenAI client.
        model: Optional Gemini model name override (defaults to ``GEMINI_MODEL``
            or ``DEFAULT_GEMINI_MODEL``).
        confidence_threshold: Optional threshold in ``[0.0, 1.0]`` above which
            results are marked ``classified`` instead of ``needs_review``.

    Returns:
        Structured dictionary with all ``CLASSIFICATION_COLUMNS`` keys.

    Raises:
        TypeError: If ``job`` is not a mapping or Pandas Series.
        ValueError: If an explicit model name or confidence threshold is invalid.
    """
    if not isinstance(job, (Mapping, pd.Series)):
        raise TypeError(
            f"Expected job to be a mapping or pandas Series, got {type(job).__name__}"
        )

    resolved_threshold = get_confidence_threshold(confidence_threshold)
    resolved_model = get_gemini_model(model)

    if _is_missing(job.get("title")) and _is_missing(job.get("description")):
        return _classification_result(
            job_category=None,
            secondary_categories=[],
            required_skills=[],
            experience_level=None,
            work_mode=None,
            confidence_score=None,
            classification_reason="Insufficient job details: title and description are empty.",
            classification_status="needs_review",
        )

    active_client = client
    if active_client is None:
        try:
            active_client = create_gemini_client()
        except ValueError:
            return _failed_result(
                "Gemini configuration error: GEMINI_API_KEY is not set."
            )
        except Exception as exc:
            return _failed_result(
                f"Gemini configuration error ({type(exc).__name__})."
            )

    prompt = build_classification_prompt(job)

    try:
        raw_text = _call_gemini_api(prompt, active_client, resolved_model)
    except Exception as exc:
        return _failed_result(f"Gemini API call failed ({type(exc).__name__}).")

    return parse_and_validate_response(
        raw_text,
        confidence_threshold=resolved_threshold,
    )


def classify_jobs(
    df: pd.DataFrame,
    *,
    client: Any | None = None,
    model: str | None = None,
    confidence_threshold: float | None = None,
) -> pd.DataFrame:
    """Classify all job listings in a DataFrame without modifying the input.

    Args:
        df: Input job listings DataFrame.
        client: Optional pre-configured or mocked GenAI client.
        model: Optional Gemini model name override.
        confidence_threshold: Optional confidence threshold override in ``[0.0, 1.0]``.

    Returns:
        A copy of ``df`` with all ``CLASSIFICATION_COLUMNS`` appended.

    Raises:
        TypeError: If ``df`` is not a Pandas DataFrame.
        ValueError: If model or confidence threshold configuration is invalid.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            f"Expected df to be a pandas DataFrame, got {type(df).__name__}"
        )

    resolved_threshold = get_confidence_threshold(confidence_threshold)
    resolved_model = get_gemini_model(model)

    result = df.copy()

    if result.empty:
        empty_cls_df = pd.DataFrame(columns=CLASSIFICATION_COLUMNS, index=result.index)
        return pd.concat([result, empty_cls_df], axis=1)

    active_client = client
    client_error: str | None = None
    if active_client is None:
        try:
            active_client = create_gemini_client()
        except ValueError:
            client_error = "Gemini configuration error: GEMINI_API_KEY is not set."
        except Exception as exc:
            client_error = f"Gemini configuration error ({type(exc).__name__})."

    records = result.to_dict(orient="records")
    classification_records: list[dict[str, Any]] = []

    for row in records:
        if _is_missing(row.get("title")) and _is_missing(row.get("description")):
            classification_records.append(
                _classification_result(
                    job_category=None,
                    secondary_categories=[],
                    required_skills=[],
                    experience_level=None,
                    work_mode=None,
                    confidence_score=None,
                    classification_reason=(
                        "Insufficient job details: title and description are empty."
                    ),
                    classification_status="needs_review",
                )
            )
        elif client_error is not None:
            classification_records.append(_failed_result(client_error))
        else:
            classification_records.append(
                classify_job(
                    row,
                    client=active_client,
                    model=resolved_model,
                    confidence_threshold=resolved_threshold,
                )
            )

    cls_df = pd.DataFrame(
        classification_records,
        columns=CLASSIFICATION_COLUMNS,
        index=result.index,
    )
    return pd.concat([result, cls_df], axis=1)
