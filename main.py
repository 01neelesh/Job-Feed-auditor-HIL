"""CLI entry point for Job-Feed-Auditor-HIL."""

import argparse
import logging
import os
from pathlib import Path
import sys

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

from src.pipeline import DEFAULT_MANUAL_MINUTES_PER_LISTING, run_pipeline


def configure_logging() -> None:
    """Configure application-wide logging."""
    log_level = os.getenv("LOG_LEVEL", "INFO").upper()
    logging.basicConfig(
        level=getattr(logging, log_level, logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse optional CLI arguments for input CSV and output directory."""
    default_input = os.getenv(
        "INPUT_FILE",
        str(Path(os.getenv("INPUT_DIR", "data/input")) / "jobs.csv"),
    )
    default_output = os.getenv("OUTPUT_DIR", "data/output")

    parser = argparse.ArgumentParser(
        description="Run the Job-Feed-Auditor-HIL audit pipeline."
    )
    parser.add_argument(
        "--input",
        default=default_input,
        help=f"Path to input CSV job feed (default: {default_input})",
    )
    parser.add_argument(
        "--output-dir",
        default=default_output,
        help=f"Directory for output CSVs and execution report (default: {default_output})",
    )
    parser.add_argument(
        "--baseline-minutes",
        type=float,
        default=None,
        help=(
            "Baseline manual screening minutes per auto-processed listing "
            f"(default: {DEFAULT_MANUAL_MINUTES_PER_LISTING})"
        ),
    )
    return parser.parse_args(argv)


def _print_summary(report: dict[str, object], output_dir: Path) -> None:
    """Print a concise, secret-free terminal summary of the pipeline run."""
    estimate = report.get("estimated_manual_screening_time_saved", {})
    minutes_saved = (
        estimate.get("estimated_minutes_saved", 0.0)
        if isinstance(estimate, dict)
        else 0.0
    )

    print("\n=== Job-Feed-Auditor-HIL Summary ===")
    print(f"Status             : {report['run_status']}")
    print(f"Total processed    : {report['total_processed_records']}")
    print(f"Verified           : {report['verified_count']}")
    print(f"Needs human review : {report['needs_human_review_count']}")
    print(f"Rejected           : {report['rejected_count']}")
    print(
        "AI classification  : "
        f"{report.get('classification_attempt_count', 0)} attempted, "
        f"{report.get('classification_skipped_count', 0)} skipped"
    )
    print(f"Processing time    : {report['processing_duration_seconds']:.2f}s")
    print(f"Est. time saved    : {minutes_saved} min (estimate)")
    print(f"Output folder      : {output_dir}")

    if (
        not report.get("api_key_configured", True)
        and int(report.get("classification_attempt_count", 0)) > 0
    ):
        print(
            "Warning            : GEMINI_API_KEY was not configured; "
            "eligible listings were routed to needs_human_review."
        )
    elif int(report.get("classification_failure_count", 0)) > 0:
        print(
            "Warning            : "
            f"{report['classification_failure_count']} listing(s) failed AI "
            "classification and were routed to needs_human_review."
        )


def main(argv: list[str] | None = None) -> int:
    """Run the Job-Feed-Auditor-HIL pipeline from the command line."""
    if load_dotenv is not None:
        load_dotenv()

    configure_logging()
    args = parse_args(argv)

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)

    try:
        result = run_pipeline(
            input_path,
            output_dir,
            manual_minutes_per_listing=args.baseline_minutes,
        )
    except (FileNotFoundError, ValueError, OSError, RuntimeError) as exc:
        print(f"Pipeline execution failed: {exc}", file=sys.stderr)
        return 1

    _print_summary(result["report"], output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
