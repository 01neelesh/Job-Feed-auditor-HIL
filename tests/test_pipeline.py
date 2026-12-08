"""Unit and integration tests for the pipeline orchestrator and CLI entry point."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest

import main as cli_main
import src.pipeline as pipeline_mod
from src.pipeline import (
    EXECUTION_REPORT_FILENAME,
    classify_eligible_jobs,
    run_pipeline,
)


class MockModels:
    """Fake Gemini models object returning preconfigured responses or raising errors."""

    def __init__(self, outcomes: list[str | Exception]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, *, model: str, contents: str, config: Any) -> Any:
        self.calls.append({"model": model, "contents": contents, "config": config})
        outcome = self._outcomes.pop(0) if len(self._outcomes) > 1 else self._outcomes[0]
        if isinstance(outcome, Exception):
            raise outcome
        return SimpleNamespace(text=outcome)


class MockGenAIClient:
    """Fake GenAI client stub for offline pipeline testing."""

    def __init__(self, outcomes: list[str | Exception]) -> None:
        self.models = MockModels(outcomes)


def _ai_json(
    category: str = "Native Android",
    confidence: float = 0.92,
    reason: str = "Matches listing title and description.",
) -> str:
    """Build a valid Gemini JSON response string."""
    return json.dumps(
        {
            "job_category": category,
            "secondary_categories": [],
            "required_skills": ["Kotlin"],
            "experience_level": "Mid",
            "work_mode": "Hybrid",
            "confidence_score": confidence,
            "classification_reason": reason,
        }
    )


def _write_csv(path: Path, rows: list[dict[str, str]]) -> Path:
    """Write job listing rows to a CSV file with all required ingestion columns."""
    columns = [
        "job_id",
        "title",
        "company",
        "salary",
        "experience",
        "description",
        "apply_url",
        "source",
    ]
    df = pd.DataFrame(rows, columns=columns)
    df.to_csv(path, index=False, encoding="utf-8")
    return path


def _synthetic_rows() -> list[dict[str, str]]:
    """Return 6 synthetic rows covering verified, review, duplicate, and invalid paths."""
    return [
        {
            "job_id": "JOB-1",
            "title": "Android Developer",
            "company": "Nimbus Apps",
            "salary": "10-14 LPA",
            "experience": "2-4 years",
            "description": "Build Kotlin Android apps.",
            "apply_url": "https://nimbus.example.com/jobs/1",
            "source": "LinkedIn",
        },
        {
            "job_id": "JOB-2",
            "title": "Python Developer",
            "company": "DataCraft",
            "salary": "",
            "experience": "3-5 years",
            "description": "Build FastAPI services.",
            "apply_url": "https://datacraft.example.com/jobs/2",
            "source": "Indeed",
        },
        {
            "job_id": "JOB-1",
            "title": "Android Developer",
            "company": "Nimbus Apps",
            "salary": "10-14 LPA",
            "experience": "2-4 years",
            "description": "Build Kotlin Android apps.",
            "apply_url": "https://nimbus.example.com/jobs/1",
            "source": "LinkedIn",
        },
        {
            "job_id": "JOB-3",
            "title": "Data Entry Executive",
            "company": "QuickHire",
            "salary": "25k/month",
            "experience": "0-1 years",
            "description": "Pay registration fee before onboarding.",
            "apply_url": "https://quickhire.example.com/apply",
            "source": "Telegram",
        },
        {
            "job_id": "JOB-4",
            "title": "Frontend Engineer",
            "company": "PixelForge",
            "salary": "8-12 LPA",
            "experience": "1-3 years",
            "description": "Build React dashboards.",
            "apply_url": "not-a-valid-url",
            "source": "Naukri",
        },
        {
            "job_id": "JOB-5",
            "title": "Python Developer",
            "company": "DataCraft",
            "salary": "12-15 LPA",
            "experience": "3-5 years",
            "description": "Backend engineering.",
            "apply_url": "https://board.example.com/jobs/999",
            "source": "Naukri",
        },
    ]


def test_run_pipeline_end_to_end_skips_ineligible_and_reconciles_counts(
    tmp_path: Path,
) -> None:
    """Verify full pipeline skips invalid/duplicate rows, classifies eligible, and reconciles."""
    input_csv = _write_csv(tmp_path / "jobs.csv", _synthetic_rows())
    out_dir = tmp_path / "nested" / "output"

    # Only 4 eligible rows should reach Gemini:
    # row 0 (JOB-1 valid), row 1 (JOB-2 warning), row 3 (JOB-3 suspicious), row 5 (JOB-5 possible_dup).
    # Row 2 (duplicate JOB-1) and row 4 (invalid URL JOB-4) must be skipped.
    client = MockGenAIClient(
        [
            _ai_json("Native Android", 0.92),
            _ai_json("Other", 0.88),
            _ai_json("Operations", 0.65),  # low confidence -> needs_review
            _ai_json("Other", 0.88),
        ]
    )

    result = run_pipeline(input_csv, out_dir, client=client)
    report = result["report"]
    reviewed_df = result["reviewed_df"]

    assert len(client.models.calls) == 4
    called_prompts = "\n".join(call["contents"] for call in client.models.calls)
    assert "Frontend Engineer" not in called_prompts  # invalid listing not sent
    assert "Data Entry Executive" in called_prompts
    assert "Backend engineering." in called_prompts  # possible duplicate still classified

    # Original row order and enriched data preserved after merging.
    assert reviewed_df["job_id"].tolist() == [
        "JOB-1",
        "JOB-2",
        "JOB-1",
        "JOB-3",
        "JOB-4",
        "JOB-5",
    ]
    assert reviewed_df["classification_status"].tolist() == [
        "classified",
        "classified",
        "skipped",
        "needs_review",
        "skipped",
        "classified",
    ]
    assert reviewed_df.loc[0, "salary_min"] == 10.0
    assert reviewed_df.loc[2, "duplicate_status"] == "duplicate"
    assert reviewed_df.loc[4, "validation_status"] == "invalid"
    assert reviewed_df.loc[5, "duplicate_status"] == "possible_duplicate"
    assert reviewed_df.loc[5, "job_category"] == "Other"
    assert reviewed_df.loc[5, "review_status"] == "needs_human_review"

    # Output directory and all 4 expected files exist.
    assert out_dir.is_dir()
    assert (out_dir / "verified_jobs.csv").is_file()
    assert (out_dir / "needs_human_review.csv").is_file()
    assert (out_dir / "rejected_jobs.csv").is_file()
    assert (out_dir / EXECUTION_REPORT_FILENAME).is_file()

    # Exact counts and reconciliation:
    assert report["run_status"] == "success"
    assert report["total_input_records"] == 6
    assert report["total_processed_records"] == 6
    assert report["verified_count"] == 2
    assert report["needs_human_review_count"] == 2
    assert report["rejected_count"] == 2
    assert report["confirmed_duplicates_count"] == 1
    assert report["possible_duplicates_count"] == 1
    assert report["validation_error_count"] == 1
    assert report["validation_warning_count"] == 1
    assert report["classification_attempt_count"] == 4
    assert report["classification_skipped_count"] == 2
    assert report["classification_success_count"] == 3
    assert report["classification_needs_review_count"] == 1
    assert report["classification_failure_count"] == 0
    assert (
        report["classification_attempt_count"] + report["classification_skipped_count"]
        == report["total_processed_records"]
    )
    assert (
        report["classification_success_count"]
        + report["classification_needs_review_count"]
        + report["classification_failure_count"]
        == report["classification_attempt_count"]
    )

    verified_df = pd.read_csv(out_dir / "verified_jobs.csv")
    review_df = pd.read_csv(out_dir / "needs_human_review.csv")
    rejected_df = pd.read_csv(out_dir / "rejected_jobs.csv")
    assert len(verified_df) + len(review_df) + len(rejected_df) == 6


def test_skip_invalid_and_confirmed_duplicate_no_gemini_calls(tmp_path: Path) -> None:
    """Verify Gemini is never called when all rows are invalid or confirmed duplicates."""
    rows = [
        _synthetic_rows()[4],  # invalid URL
        {
            **_synthetic_rows()[0],
            "company": "",  # missing required company -> invalid
        },
    ]
    input_csv = _write_csv(tmp_path / "all_invalid.csv", rows)
    out_dir = tmp_path / "out"
    client = MockGenAIClient([RuntimeError("Should never be called")])

    result = run_pipeline(input_csv, out_dir, client=client)
    report = result["report"]

    assert len(client.models.calls) == 0
    assert report["run_status"] == "success"
    assert report["classification_attempt_count"] == 0
    assert report["classification_skipped_count"] == 2
    assert report["rejected_count"] == 2
    assert report["verified_count"] == 0


def test_classify_eligible_jobs_preserves_duplicate_index_labels_and_order() -> None:
    """Verify duplicate and custom index labels merge cleanly without row collisions."""
    df = pd.DataFrame(
        [
            {
                "job_id": "J-VALID",
                "title": "Android Developer",
                "company": "Nimbus",
                "description": "Kotlin app development.",
                "validation_status": "valid",
                "duplicate_status": "unique",
                "salary_min": 10.0,
            },
            {
                "job_id": "J-INVALID",
                "title": "Broken Listing",
                "company": "",
                "description": "Missing company.",
                "validation_status": "invalid",
                "duplicate_status": "unique",
                "salary_min": 8.0,
            },
            {
                "job_id": "J-POSSIBLE-DUP",
                "title": "Operations Associate",
                "company": "SwiftLogix",
                "description": "Vendor onboarding.",
                "validation_status": "warning",
                "duplicate_status": "possible_duplicate",
                "salary_min": None,
            },
            {
                "job_id": "J-CONFIRMED-DUP",
                "title": "Android Developer",
                "company": "Nimbus",
                "description": "Duplicate posting.",
                "validation_status": "valid",
                "duplicate_status": "duplicate",
                "salary_min": 10.0,
            },
        ],
        index=[5, 5, 9, 5],
    )
    snapshot = df.copy(deep=True)
    client = MockGenAIClient(
        [
            _ai_json("Native Android", 0.93),
            _ai_json("Operations", 0.87),
        ]
    )

    merged_df, attempts, skipped = classify_eligible_jobs(df, client=client)

    pd.testing.assert_frame_equal(df, snapshot)
    assert attempts == 2
    assert skipped == 2
    assert len(client.models.calls) == 2
    assert merged_df.index.tolist() == [5, 5, 9, 5]
    assert merged_df["job_id"].tolist() == [
        "J-VALID",
        "J-INVALID",
        "J-POSSIBLE-DUP",
        "J-CONFIRMED-DUP",
    ]
    assert merged_df["classification_status"].tolist() == [
        "classified",
        "skipped",
        "classified",
        "skipped",
    ]
    assert merged_df["job_category"].tolist() == [
        "Native Android",
        None,
        "Operations",
        None,
    ]
    assert merged_df["salary_min"].iloc[0] == 10.0
    assert merged_df["salary_min"].iloc[1] == 8.0


def test_run_pipeline_execution_order_and_module_arguments(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify stages execute in strict order and classify_jobs gets only eligible rows."""
    # 1 valid row + 1 invalid row -> classify_jobs should receive only the 1 valid row.
    rows = [_synthetic_rows()[0], _synthetic_rows()[4]]
    input_csv = _write_csv(tmp_path / "jobs.csv", rows)
    out_dir = tmp_path / "out"
    client = MockGenAIClient([_ai_json("Native Android", 0.90)])

    call_log: list[tuple[str, Any]] = []
    orig_load = pipeline_mod.load_jobs_csv
    orig_norm = pipeline_mod.normalize_jobs
    orig_val = pipeline_mod.validate_jobs
    orig_dup = pipeline_mod.detect_duplicates
    orig_cls = pipeline_mod.classify_jobs
    orig_rev = pipeline_mod.route_for_review
    orig_exp = pipeline_mod.export_review_outputs

    def spy_load(path: Any) -> pd.DataFrame:
        out = orig_load(path)
        call_log.append(("load", (path, out)))
        return out

    def spy_norm(df: pd.DataFrame) -> pd.DataFrame:
        assert df is call_log[-1][1][1]
        out = orig_norm(df)
        call_log.append(("normalize", out))
        return out

    def spy_val(df: pd.DataFrame) -> pd.DataFrame:
        assert df is call_log[-1][1]
        out = orig_val(df)
        call_log.append(("validate", out))
        return out

    def spy_dup(df: pd.DataFrame) -> pd.DataFrame:
        assert df is call_log[-1][1]
        out = orig_dup(df)
        call_log.append(("deduplicate", out))
        return out

    def spy_cls(df: pd.DataFrame, **kwargs: Any) -> pd.DataFrame:
        assert len(df) == 1
        assert df.iloc[0]["job_id"] == "JOB-1"
        assert kwargs["client"] is client
        assert kwargs["model"] == "custom-model"
        assert kwargs["confidence_threshold"] == 0.8
        out = orig_cls(df, **kwargs)
        call_log.append(("classify", out))
        return out

    def spy_rev(df: pd.DataFrame) -> pd.DataFrame:
        assert len(df) == 2
        assert df["classification_status"].tolist() == ["classified", "skipped"]
        out = orig_rev(df)
        call_log.append(("review", out))
        return out

    def spy_exp(df: pd.DataFrame, target_dir: Any) -> dict[str, Path]:
        assert df is call_log[-1][1]
        assert target_dir == out_dir
        out = orig_exp(df, target_dir)
        call_log.append(("export", out))
        return out

    monkeypatch.setattr(pipeline_mod, "load_jobs_csv", spy_load)
    monkeypatch.setattr(pipeline_mod, "normalize_jobs", spy_norm)
    monkeypatch.setattr(pipeline_mod, "validate_jobs", spy_val)
    monkeypatch.setattr(pipeline_mod, "detect_duplicates", spy_dup)
    monkeypatch.setattr(pipeline_mod, "classify_jobs", spy_cls)
    monkeypatch.setattr(pipeline_mod, "route_for_review", spy_rev)
    monkeypatch.setattr(pipeline_mod, "export_review_outputs", spy_exp)

    run_pipeline(
        input_csv,
        out_dir,
        client=client,
        model="custom-model",
        confidence_threshold=0.8,
    )

    assert [name for name, _ in call_log] == [
        "load",
        "normalize",
        "validate",
        "deduplicate",
        "classify",
        "review",
        "export",
    ]
    assert call_log[0][1][0] == input_csv


def test_run_pipeline_estimated_time_saved_calculation(tmp_path: Path) -> None:
    """Verify time-saved estimate counts only verified+rejected and excludes review."""
    input_csv = _write_csv(tmp_path / "jobs.csv", _synthetic_rows())
    out_dir = tmp_path / "out"
    client = MockGenAIClient(
        [
            _ai_json("Native Android", 0.92),
            _ai_json("Other", 0.88),
            _ai_json("Operations", 0.65),
            _ai_json("Other", 0.88),
        ]
    )

    result = run_pipeline(
        input_csv,
        out_dir,
        client=client,
        manual_minutes_per_listing=3.5,
    )
    est = result["report"]["estimated_manual_screening_time_saved"]

    # verified=2, rejected=2 -> auto=4; needs_human_review=2 excluded.
    assert est["is_estimate"] is True
    assert "not measured productivity" in est["note"].lower()
    assert est["baseline_minutes_per_listing"] == 3.5
    assert est["automatically_processed_count"] == 4
    assert est["excluded_human_review_count"] == 2
    assert est["estimated_minutes_saved"] == 14.0
    assert est["formula"] == "(verified_count + rejected_count) * baseline_minutes_per_listing"


def test_run_pipeline_missing_api_key_routes_eligible_to_review_and_rejects_invalid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify missing GEMINI_API_KEY skips invalid rows and routes eligible ones to review."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    # 2 eligible rows (JOB-1, JOB-2) + 1 invalid row (JOB-4).
    rows = [_synthetic_rows()[0], _synthetic_rows()[1], _synthetic_rows()[4]]
    input_csv = _write_csv(tmp_path / "jobs.csv", rows)
    out_dir = tmp_path / "out"

    result = run_pipeline(input_csv, out_dir)
    report = result["report"]

    assert report["run_status"] == "completed_with_warnings"
    assert report["api_key_configured"] is False
    assert report["verified_count"] == 0
    assert report["needs_human_review_count"] == 2
    assert report["rejected_count"] == 1
    assert report["classification_attempt_count"] == 2
    assert report["classification_skipped_count"] == 1
    assert report["classification_success_count"] == 0
    assert report["classification_failure_count"] == 2


def test_run_pipeline_individual_gemini_failure_does_not_crash(tmp_path: Path) -> None:
    """Verify individual Gemini failures route failed rows to review while keeping skipped."""
    rows = [_synthetic_rows()[0], _synthetic_rows()[1], _synthetic_rows()[4]]
    input_csv = _write_csv(tmp_path / "jobs.csv", rows)
    out_dir = tmp_path / "out"
    client = MockGenAIClient(
        [
            _ai_json("Native Android", 0.91),
            RuntimeError("503 Service Unavailable"),
        ]
    )

    result = run_pipeline(input_csv, out_dir, client=client)
    report = result["report"]

    assert report["run_status"] == "completed_with_warnings"
    assert report["total_processed_records"] == 3
    assert report["verified_count"] == 1
    assert report["needs_human_review_count"] == 1
    assert report["rejected_count"] == 1
    assert report["classification_attempt_count"] == 2
    assert report["classification_skipped_count"] == 1
    assert report["classification_success_count"] == 1
    assert report["classification_failure_count"] == 1


def test_run_pipeline_header_only_empty_csv(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify header-only CSV (0 rows) runs cleanly without calling Gemini."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    input_csv = _write_csv(tmp_path / "empty_rows.csv", [])
    out_dir = tmp_path / "out"

    result = run_pipeline(input_csv, out_dir)
    report = result["report"]

    assert report["run_status"] == "success"
    assert report["total_input_records"] == 0
    assert report["total_processed_records"] == 0
    assert report["classification_attempt_count"] == 0
    assert report["classification_skipped_count"] == 0
    assert report["estimated_manual_screening_time_saved"]["estimated_minutes_saved"] == 0.0
    assert len(pd.read_csv(out_dir / "verified_jobs.csv")) == 0
    assert len(pd.read_csv(out_dir / "needs_human_review.csv")) == 0
    assert len(pd.read_csv(out_dir / "rejected_jobs.csv")) == 0


def test_run_pipeline_missing_input_file_writes_failed_report_and_raises(
    tmp_path: Path,
) -> None:
    """Verify missing input CSV raises FileNotFoundError and records failed report."""
    missing_csv = tmp_path / "missing.csv"
    out_dir = tmp_path / "out"

    with pytest.raises(FileNotFoundError):
        run_pipeline(missing_csv, out_dir)

    report = json.loads((out_dir / EXECUTION_REPORT_FILENAME).read_text(encoding="utf-8"))
    assert report["run_status"] == "failed"
    assert "FileNotFoundError" in report["error"]
    assert report["total_input_records"] == 0


def test_run_pipeline_zero_byte_empty_csv_writes_failed_report_and_raises(
    tmp_path: Path,
) -> None:
    """Verify 0-byte empty CSV raises ValueError and records failed report."""
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")
    out_dir = tmp_path / "out"

    with pytest.raises(ValueError, match="CSV file is empty"):
        run_pipeline(empty_csv, out_dir)

    report = json.loads((out_dir / EXECUTION_REPORT_FILENAME).read_text(encoding="utf-8"))
    assert report["run_status"] == "failed"
    assert "ValueError" in report["error"]


def test_run_pipeline_missing_required_columns_writes_failed_report_and_raises(
    tmp_path: Path,
) -> None:
    """Verify missing mandatory CSV columns raise ValueError and record failed report."""
    bad_csv = tmp_path / "bad_cols.csv"
    bad_csv.write_text("job_id,title\nJ1,Dev\n", encoding="utf-8")
    out_dir = tmp_path / "out"

    with pytest.raises(ValueError, match="Missing required CSV column"):
        run_pipeline(bad_csv, out_dir)

    report = json.loads((out_dir / EXECUTION_REPORT_FILENAME).read_text(encoding="utf-8"))
    assert report["run_status"] == "failed"
    assert "Missing required CSV column" in report["error"]


def test_main_cli_summary_and_failure_exit_codes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify main.py prints concise summary on success and returns 1 on failure."""
    input_csv = _write_csv(tmp_path / "jobs.csv", _synthetic_rows()[:1])
    out_dir = tmp_path / "cli_out"
    monkeypatch.setenv("GEMINI_API_KEY", "super-secret-do-not-print")

    fake_client = MockGenAIClient([_ai_json("Native Android", 0.95)])
    orig_run_pipeline = pipeline_mod.run_pipeline

    def run_with_mock_client(*args: Any, **kwargs: Any) -> dict[str, Any]:
        kwargs["client"] = fake_client
        return orig_run_pipeline(*args, **kwargs)

    monkeypatch.setattr(cli_main, "run_pipeline", run_with_mock_client)

    exit_code = cli_main.main(["--input", str(input_csv), "--output-dir", str(out_dir)])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "Total processed" in captured.out
    assert "Verified" in captured.out
    assert "Needs human review" in captured.out
    assert "Rejected" in captured.out
    assert "AI classification" in captured.out
    assert "Processing time" in captured.out
    assert "Output folder" in captured.out
    assert "super-secret-do-not-print" not in captured.out
    assert "Build Kotlin Android apps." not in captured.out

    # Verify CLI error exit code when input file does not exist.
    monkeypatch.setattr(cli_main, "run_pipeline", orig_run_pipeline)
    fail_code = cli_main.main(
        ["--input", str(tmp_path / "missing.csv"), "--output-dir", str(out_dir)]
    )
    fail_captured = capsys.readouterr()
    assert fail_code == 1
    assert "Pipeline execution failed" in fail_captured.err


def test_run_pipeline_csv_export_failure_writes_failed_report_and_raises(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify CSV export OSError records a failed report and propagates the error."""
    input_csv = _write_csv(tmp_path / "jobs.csv", _synthetic_rows()[:1])
    out_dir = tmp_path / "out"
    client = MockGenAIClient([_ai_json("Native Android", 0.90)])

    def failing_export(*args: Any, **kwargs: Any) -> dict[str, Path]:
        raise PermissionError("Disk write denied")

    monkeypatch.setattr(pipeline_mod, "export_review_outputs", failing_export)

    with pytest.raises(PermissionError, match="Disk write denied"):
        run_pipeline(input_csv, out_dir, client=client)

    report = json.loads((out_dir / EXECUTION_REPORT_FILENAME).read_text(encoding="utf-8"))
    assert report["run_status"] == "failed"
    assert "PermissionError" in report["error"]
    assert report["total_input_records"] == 1
