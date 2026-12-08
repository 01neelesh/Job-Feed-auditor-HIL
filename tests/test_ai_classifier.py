"""Unit tests for the Gemini AI job classifier module (fully mocked, no network)."""

import json
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest

from src.ai_classifier import (
    _SYSTEM_INSTRUCTION,
    CLASSIFICATION_COLUMNS,
    DEFAULT_GEMINI_MODEL,
    JOB_CATEGORIES,
    classify_job,
    classify_jobs,
    create_gemini_client,
    get_confidence_threshold,
    get_gemini_model,
)


class MockModels:
    """Fake Gemini models namespace returning deterministic responses."""

    def __init__(self, responses: list[str] | Exception) -> None:
        self._responses = responses
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, *, model: str, contents: str, config: Any) -> Any:
        self.calls.append({"model": model, "contents": contents, "config": config})
        if isinstance(self._responses, Exception):
            raise self._responses
        text = self._responses.pop(0) if len(self._responses) > 1 else self._responses[0]
        return SimpleNamespace(text=text)


class MockGenAIClient:
    """Fake google.genai.Client stub for offline unit testing."""

    def __init__(self, responses: list[str] | Exception) -> None:
        self.models = MockModels(responses)


def _make_job(**overrides: object) -> dict[str, object]:
    """Build a sample job dictionary with optional field overrides."""
    job: dict[str, object] = {
        "job_id": "JOB-1",
        "title": "Android Developer",
        "company": "Nimbus Apps",
        "description": "Build Kotlin Android apps using Jetpack Compose.",
        "skills": "Kotlin, Jetpack Compose, REST",
        "apply_url": "https://example.com/apply",
        "source": "LinkedIn",
    }
    job.update(overrides)
    return job


def _make_json_payload(**overrides: object) -> str:
    """Build a valid JSON response string matching the classifier schema."""
    payload: dict[str, object] = {
        "job_category": "Native Android",
        "secondary_categories": [],
        "required_skills": ["Kotlin", "Jetpack Compose"],
        "experience_level": "Mid",
        "work_mode": "Hybrid",
        "confidence_score": 0.92,
        "classification_reason": "Title and description specify native Android Kotlin work.",
    }
    payload.update(overrides)
    return json.dumps(payload)


@pytest.mark.parametrize("category", JOB_CATEGORIES)
def test_classify_job_all_main_categories(category: str) -> None:
    """Verify each of the five primary categories is accepted when valid."""
    client = MockGenAIClient([_make_json_payload(job_category=category, confidence_score=0.88)])

    result = classify_job(_make_job(), client=client)

    assert result["job_category"] == category
    assert result["classification_status"] == "classified"
    assert result["confidence_score"] == 0.88


def test_classify_job_valid_structured_response() -> None:
    """Verify full structured response fields including secondary categories and skills."""
    client = MockGenAIClient(
        [
            _make_json_payload(
                job_category="AI Automation",
                secondary_categories=["Operations", "AI Automation"],
                required_skills=["Python", "LLM Agents", "n8n"],
                experience_level="Intern",
                work_mode="Remote",
                confidence_score=0.75,
                classification_reason="Focuses on workflow automation and LLM evaluation.",
            )
        ]
    )

    result = classify_job(
        _make_job(
            title="AI Automation Intern",
            description="Build workflow automation scripts and LLM pipelines.",
        ),
        client=client,
    )

    assert result == {
        "job_category": "AI Automation",
        "secondary_categories": ["Operations"],
        "required_skills": ["Python", "LLM Agents", "n8n"],
        "experience_level": "Intern",
        "work_mode": "Remote",
        "confidence_score": 0.75,
        "classification_reason": "Focuses on workflow automation and LLM evaluation.",
        "classification_status": "classified",
    }
    assert len(client.models.calls) == 1
    assert client.models.calls[0]["model"] == DEFAULT_GEMINI_MODEL


@pytest.mark.parametrize("bad_json", ["not json at all", "{incomplete", '["list", "not", "dict"]'])
def test_classify_job_invalid_json_returns_failed(bad_json: str) -> None:
    """Verify malformed JSON or non-object JSON fails without inventing a category."""
    client = MockGenAIClient([bad_json])

    result = classify_job(_make_job(), client=client)

    assert result["classification_status"] == "failed"
    assert result["job_category"] is None
    assert result["confidence_score"] is None
    assert result["secondary_categories"] == []
    assert result["required_skills"] == []


@pytest.mark.parametrize(
    "missing_key",
    [
        "job_category",
        "confidence_score",
        "classification_reason",
    ],
)
def test_classify_job_missing_response_fields_returns_failed(missing_key: str) -> None:
    """Verify responses missing any core schema key are rejected as failed."""
    payload = json.loads(_make_json_payload())
    del payload[missing_key]
    client = MockGenAIClient([json.dumps(payload)])

    result = classify_job(_make_job(), client=client)

    assert result["classification_status"] == "failed"
    assert result["job_category"] is None
    assert missing_key in result["classification_reason"]


def test_classify_job_missing_optional_fields_succeeds() -> None:
    """Verify omitted/null/blank optional fields do not cause classification failure."""
    payload = {
        "job_category": "Operations",
        "confidence_score": 0.85,
        "classification_reason": "Vendor coordination and dispatch scheduling role.",
        "work_mode": None,
        "experience_level": "",
        "required_skills": None,
    }
    client = MockGenAIClient([json.dumps(payload)])

    result = classify_job(
        _make_job(
            title="Operations Associate",
            description="Coordinate vendor onboarding and daily dispatch schedules.",
            skills="",
        ),
        client=client,
    )

    assert result["classification_status"] == "classified"
    assert result["job_category"] == "Operations"
    assert result["secondary_categories"] == []
    assert result["required_skills"] == []
    assert result["experience_level"] is None
    assert result["work_mode"] is None


def test_classify_job_unexpected_category_rejected() -> None:
    """Verify categories outside the 5 allowed values are rejected."""
    client = MockGenAIClient([_make_json_payload(job_category="Crypto Trading")])

    result = classify_job(_make_job(), client=client)

    assert result["classification_status"] == "failed"
    assert result["job_category"] is None


@pytest.mark.parametrize("bad_score", [-0.1, 1.01, "0.85", True, None])
def test_classify_job_invalid_confidence_score_returns_failed(bad_score: object) -> None:
    """Verify out-of-range or non-numeric confidence scores are rejected as failed."""
    client = MockGenAIClient([_make_json_payload(confidence_score=bad_score)])

    result = classify_job(_make_job(), client=client)

    assert result["classification_status"] == "failed"
    assert result["job_category"] is None
    assert result["confidence_score"] is None


def test_classify_job_confidence_below_threshold_routes_to_needs_review() -> None:
    """Verify confidence < 0.75 keeps structured predictions but marks needs_review."""
    client = MockGenAIClient([_make_json_payload(confidence_score=0.74)])

    result = classify_job(_make_job(), client=client)

    assert result["classification_status"] == "needs_review"
    assert result["job_category"] == "Native Android"
    assert result["confidence_score"] == 0.74


def test_classify_job_configurable_threshold_and_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify GEMINI_MODEL and CLASSIFICATION_CONFIDENCE_THRESHOLD env configuration."""
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-pro")
    monkeypatch.setenv("CLASSIFICATION_CONFIDENCE_THRESHOLD", "0.90")
    client = MockGenAIClient([_make_json_payload(confidence_score=0.85)])

    result = classify_job(_make_job(), client=client)

    assert get_gemini_model() == "gemini-2.5-pro"
    assert client.models.calls[0]["model"] == "gemini-2.5-pro"
    assert result["classification_status"] == "needs_review"


def test_classify_job_api_exception_returns_failed_without_inventing() -> None:
    """Verify API exceptions are caught cleanly and never expose raw exception text."""
    client = MockGenAIClient(RuntimeError("503 Service Unavailable key=dummy-secret"))

    result = classify_job(_make_job(), client=client)

    assert result["classification_status"] == "failed"
    assert result["job_category"] is None
    assert result["confidence_score"] is None
    assert "RuntimeError" in result["classification_reason"]
    assert "dummy-secret" not in result["classification_reason"]


@pytest.mark.parametrize("bad_threshold", [float("nan"), float("inf"), float("-inf")])
def test_get_confidence_threshold_rejects_non_finite_values(bad_threshold: float) -> None:
    """Verify NaN and positive/negative infinity thresholds are rejected."""
    with pytest.raises(ValueError, match="between 0.0 and 1.0"):
        get_confidence_threshold(bad_threshold)


@pytest.mark.parametrize("bad_env_threshold", ["nan", "inf", "-inf"])
def test_get_confidence_threshold_rejects_non_finite_env_values(
    monkeypatch: pytest.MonkeyPatch,
    bad_env_threshold: str,
) -> None:
    """Verify non-finite CLASSIFICATION_CONFIDENCE_THRESHOLD env vars are rejected."""
    monkeypatch.setenv("CLASSIFICATION_CONFIDENCE_THRESHOLD", bad_env_threshold)

    with pytest.raises(ValueError, match="between 0.0 and 1.0"):
        get_confidence_threshold()


def test_classify_job_missing_api_key_fails_safely(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify missing GEMINI_API_KEY fails safely without leaking secrets."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        create_gemini_client()

    result = classify_job(_make_job())
    assert result["classification_status"] == "failed"
    assert result["job_category"] is None
    assert "GEMINI_API_KEY" in result["classification_reason"]


def test_classify_job_empty_title_and_description() -> None:
    """Verify empty title+description skips API call; single-field empty still works."""
    client = MockGenAIClient([_make_json_payload(confidence_score=0.65)])

    both_empty = classify_job(
        _make_job(title="", description="   "),
        client=client,
    )
    assert both_empty["classification_status"] == "needs_review"
    assert both_empty["job_category"] is None
    assert len(client.models.calls) == 0

    only_desc_empty = classify_job(
        _make_job(title="Operations Associate", description=""),
        client=client,
    )
    assert only_desc_empty["classification_status"] == "needs_review"
    assert len(client.models.calls) == 1


def test_classify_jobs_multiple_rows_and_immutability() -> None:
    """Verify classify_jobs classifies multiple rows without mutating input DataFrame."""
    source_df = pd.DataFrame(
        [
            _make_job(job_id="J1", title="Android Developer", description="Kotlin & Compose"),
            _make_job(
                job_id="J2",
                title="Operations Associate",
                description="Manage vendor onboarding and daily dispatch schedules.",
                skills="Excel, Operations",
            ),
            _make_job(job_id="J3", title="", description=""),
        ],
        index=[100, 200, 300],
    )
    snapshot = source_df.copy(deep=True)

    client = MockGenAIClient(
        [
            _make_json_payload(job_category="Native Android", confidence_score=0.95),
            _make_json_payload(
                job_category="Operations",
                required_skills=["Excel", "Vendor Coordination"],
                confidence_score=0.81,
            ),
        ]
    )

    classified_df = classify_jobs(source_df, client=client)

    # Original DataFrame must remain untouched.
    pd.testing.assert_frame_equal(source_df, snapshot)
    assert classified_df.index.tolist() == [100, 200, 300]

    for col in source_df.columns:
        assert classified_df[col].tolist() == source_df[col].tolist()
    for col in CLASSIFICATION_COLUMNS:
        assert col in classified_df.columns

    assert classified_df.loc[100, "job_category"] == "Native Android"
    assert classified_df.loc[100, "classification_status"] == "classified"
    assert classified_df.loc[200, "job_category"] == "Operations"
    assert classified_df.loc[200, "classification_status"] == "classified"
    assert classified_df.loc[300, "classification_status"] == "needs_review"
    assert classified_df.loc[300, "job_category"] is None


def test_classify_jobs_empty_dataframe_preserves_schema(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify empty DataFrame returns schema columns without needing GEMINI_API_KEY."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    empty_df = pd.DataFrame(columns=["job_id", "title", "company", "description"])

    result = classify_jobs(empty_df)

    assert result.empty
    for col in ("job_id", "title", "company", "description", *CLASSIFICATION_COLUMNS):
        assert col in result.columns


def test_system_instruction_contains_explicit_category_definitions() -> None:
    """Verify _SYSTEM_INSTRUCTION defines all 5 categories and software dev guardrail."""
    for category in JOB_CATEGORIES:
        assert category in _SYSTEM_INSTRUCTION

    lower_instr = _SYSTEM_INSTRUCTION.lower()
    assert "kotlin" in lower_instr
    assert "llm" in lower_instr
    assert "ngos" in lower_instr
    assert "programme operations" in lower_instr
    assert "general software engineering" in lower_instr
    assert "do not interpret the word 'development' alone as development sector" in lower_instr
    assert "must not be classified as development sector" in lower_instr

    client = MockGenAIClient([_make_json_payload(job_category="Other", confidence_score=0.9)])
    classify_job(
        _make_job(title="Frontend Developer", description="Build React web apps."),
        client=client,
    )
    assert client.models.calls[0]["config"].system_instruction == _SYSTEM_INSTRUCTION
