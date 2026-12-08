"""CSV ingestion module for loading raw job feed data."""

from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS: tuple[str, ...] = (
    "job_id",
    "title",
    "company",
    "salary",
    "experience",
    "description",
    "apply_url",
    "source",
)


def _resolve_csv_path(file_path: str | Path) -> Path:
    """Validate and resolve a CSV file path.

    Args:
        file_path: Path to the CSV file as a string or Path object.

    Returns:
        A validated Path pointing to an existing file.

    Raises:
        FileNotFoundError: If the path does not exist.
        ValueError: If the path exists but is not a file.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")
    if not path.is_file():
        raise ValueError(f"Expected a file path, but got a non-file path: {path}")
    return path


def validate_columns(
    df: pd.DataFrame,
    required_columns: tuple[str, ...] = REQUIRED_COLUMNS,
) -> None:
    """Verify that all mandatory columns are present in a DataFrame.

    Args:
        df: Loaded job feed DataFrame.
        required_columns: Column names required for downstream processing.

    Raises:
        ValueError: If one or more required columns are missing.
    """
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        missing_str = ", ".join(missing_columns)
        raise ValueError(f"Missing required CSV column(s): {missing_str}")


def load_jobs_csv(file_path: str | Path) -> pd.DataFrame:
    """Load a job feed CSV file into a DataFrame while preserving raw values.

    Reads all cells as strings and disables default NA parsing so that original
    input values are preserved and empty cells become empty strings rather than
    causing type coercion or unexpected float NaN values.

    Args:
        file_path: Relative or absolute path to the input CSV file.

    Returns:
        A Pandas DataFrame containing the raw job listings.

    Raises:
        FileNotFoundError: If the CSV file does not exist.
        ValueError: If the path is invalid, the CSV is empty or malformed, or
            required columns are missing.
    """
    path = _resolve_csv_path(file_path)

    try:
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"CSV file is empty: {path}") from exc
    except pd.errors.ParserError as exc:
        raise ValueError(f"Failed to parse CSV file '{path}': {exc}") from exc
    except UnicodeDecodeError as exc:
        raise ValueError(f"Unable to decode CSV file '{path}' as UTF-8: {exc}") from exc

    validate_columns(df)
    return df
