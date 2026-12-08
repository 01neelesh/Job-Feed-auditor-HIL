"""Entry point for Job-Feed-Auditor-HIL."""

import logging
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None


def configure_logging() -> None:
    """Configure application-wide logging."""
    log_level = os.getenv("LOG_LEVEL", "INFO").upper()
    logging.basicConfig(
        level=getattr(logging, log_level, logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


def main() -> None:
    """Run the Job-Feed-Auditor-HIL application."""
    if load_dotenv is not None:
        load_dotenv()

    configure_logging()
    logger = logging.getLogger(__name__)

    input_dir = Path(os.getenv("INPUT_DIR", "data/input"))
    output_dir = Path(os.getenv("OUTPUT_DIR", "data/output"))

    logger.info("Job-Feed-Auditor-HIL initialized.")
    logger.info("Input directory: %s", input_dir.resolve())
    logger.info("Output directory: %s", output_dir.resolve())


if __name__ == "__main__":
    main()
