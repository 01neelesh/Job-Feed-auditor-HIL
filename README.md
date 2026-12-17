# JOB FEED / AUDIT PIPELINE

<p align="center">
  <strong>INGEST → NORMALISE → VALIDATE → CLASSIFY → REVIEW</strong>
</p>

<p align="center">
  <code>PYTHON</code> · <code>GEMINI</code> · <code>PANDAS</code> · <code>PYTEST</code> · <code>HUMAN-IN-THE-LOOP</code>
</p>

A Python pipeline that turns inconsistent job-feed CSVs into structured, reviewable records. It combines deterministic data checks with Gemini-assisted classification, then routes listings into verified, human-review, and rejected outputs.

**Design principle:** AI helps interpret ambiguous job descriptions; deterministic code handles format checks, normalization, duplicate detection, and routing. Low confidence or model failure is a reason to ask for human review—not to invent an answer.

> This is a local CLI MVP. The review dashboard directory is a placeholder; there is no interactive dashboard yet.

**Quick navigation:** [Setup](#getting-started-windows) · [Architecture](#architecture) · [Pipeline stages](#eight-stage-pipeline) · [Outputs](#output-files--enriched-columns) · [Safeguards](#human-in-the-loop-safeguards--duplicate-behaviour) · [Limitations](#known-limitations)

## Intended Users

- **Job-board and job-feed curators** reviewing incoming multi-source listings before publication.
- **Recruitment and programme operations teams** triaging duplicate, incomplete, or unusual postings.
- **Data and quality-assurance teams** needing deterministic validation, structured AI categorization, and auditable human-review queues.

## Project Structure

```text
Job-Feed-Auditor-HIL/
├── data/
│   ├── input/          # Tracked sample input feed (jobs.csv)
│   └── output/         # Generated runtime outputs (ignored by Git)
├── src/
│   ├── __init__.py
│   ├── ingestion.py    # CSV loader and mandatory schema validation
│   ├── normalizer.py   # INR salary and experience normalization
│   ├── validator.py    # Required field, URL syntax, and suspicious-phrase checks
│   ├── deduplicator.py # Deterministic job_id, URL, and title+company matching
│   ├── ai_classifier.py# Structured Gemini classification with confidence routing
│   ├── review.py       # HIL routing, bucket splitting, and CSV export
│   └── pipeline.py     # End-to-end orchestration and execution_report.json
├── tests/              # Offline pytest suite (Gemini calls mocked)
├── dashboard/          # Placeholder directory for a future review UI
├── main.py             # CLI entry point
├── requirements.txt    # Python dependencies
├── .env.example        # Sample environment configuration
└── README.md           # Project documentation
```

## Getting Started (Windows)

1. **Create and activate a virtual environment**

   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

2. **Install dependencies**

   ```powershell
   pip install -r requirements.txt
   ```

3. **Configure environment variables**

   Copy `.env.example` to `.env` and add your Gemini API key (never commit `.env` or real keys):

   ```powershell
   Copy-Item .env.example .env
   ```

   Key variables in `.env`:
   - `GEMINI_API_KEY`: Your Gemini API key (kept local and ignored by Git).
   - `GEMINI_MODEL`: Gemini model identifier (default: `gemini-3.1-flash-lite`).
   - `CLASSIFICATION_CONFIDENCE_THRESHOLD`: Confidence routing threshold in `[0.0, 1.0]` (default: `0.75`).

4. **Run the pipeline**

   ```powershell
   .venv\Scripts\python.exe main.py
   ```

   Optional CLI flags:
   - `--input <path>`: Override the input CSV path (default: `data/input/jobs.csv`).
   - `--output-dir <path>`: Override the output folder (default: `data/output`).
   - `--baseline-minutes <float>`: Baseline manual screening minutes per automatically processed listing (default: `2.0`).

   Example with custom arguments:

   ```powershell
   .venv\Scripts\python.exe main.py --input data/input/jobs.csv --output-dir data/output --baseline-minutes 2.0
   ```

5. **Run the offline test suite**

   ```powershell
   .venv\Scripts\python.exe -m pytest -v
   ```

## Architecture

The following diagram illustrates the end-to-end job listing audit pipeline.

```mermaid
flowchart TD
    A["Input: jobs.csv"] --> B["main.py"]
    C[".env configuration"] --> B
    B --> D["Ingestion"]
    D --> E["Normalization"]
    E --> F["Validation"]
    F --> G["Deduplication"]
    G --> H{"Eligibility filter"}
    H -->|"Invalid or duplicate"| I["Skip AI"]
    H -->|"Eligible"| J["Gemini AI classification"]
    I --> K["Human-in-the-Loop routing"]
    J --> K
    J -.->|"Failure or uncertainty"| K
    K --> L{"Review routing"}
    L --> M["Verified"]
    L --> N["Needs human review"]
    L --> O["Rejected"]
    M --> P["verified_jobs.csv"]
    N --> Q["needs_human_review.csv"]
    O --> R["rejected_jobs.csv"]
    K --> S["Execution reporting"]
    S --> T["execution_report.json"]
```

## Eight-Stage Pipeline

1. **CSV ingestion** (`src/ingestion.py`): Reads raw CSV text without type coercion and verifies required input columns.
2. **Salary and experience normalization** (`src/normalizer.py`): Parses INR salary ranges (`LPA`, `/month`) and experience ranges without silently converting foreign currencies or annual CTC.
3. **Deterministic validation** (`src/validator.py`): Checks required fields, HTTP/HTTPS URL syntax (no network calls), optional-field warnings, and suspicious phrases.
4. **Duplicate detection** (`src/deduplicator.py`): Flags repeated `job_id`s and normalized `apply_url`s as `duplicate`, and matching `title` + `company` as `possible_duplicate`.
5. **Eligibility filtering before AI classification** (`src/pipeline.py`): Skips rows already marked `invalid` or confirmed `duplicate` (`classification_status = "skipped"`).
6. **Gemini-assisted job classification** (`src/ai_classifier.py`): Classifies eligible listings into structured JSON categories with model-reported confidence scores.
7. **Human-in-the-loop review routing** (`src/review.py`): Partitions every row into `verified`, `needs_human_review`, or `rejected` with blank `human_decision`.
8. **CSV export and execution reporting** (`src/review.py` + `src/pipeline.py`): Writes the three CSV buckets and `execution_report.json` to the output folder.

### AI Classification Categories

- `Native Android`: Android app development, Kotlin, Java, Jetpack Compose, and Android-specific technologies.
- `AI Automation`: LLM applications, AI agents, workflow automation, n8n, and related automation.
- `Development Sector`: NGOs, nonprofits, CSR, social impact, rural development, public policy, and international development.
- `Operations`: Programme operations, business operations, administration, coordination, and support.
- `Other`: General software engineering, web development, QA, data engineering, and roles that do not fit the other categories.

## Output Files & Enriched Columns

Running the pipeline writes four files to `data/output/` (ignored by `.gitignore` so local runs keep Git clean):

- `verified_jobs.csv`: Validated, non-duplicate, confidently classified listings.
- `needs_human_review.csv`: Listings flagged for human inspection (`validation_status == "needs_review"`, `possible_duplicate`, low-confidence or failed AI classification, or ambiguous salary/experience).
- `rejected_jobs.csv`: Listings with `validation_status == "invalid"` or confirmed `duplicate_status == "duplicate"`.
- `execution_report.json`: Run-level metrics and audit summary.

Each CSV preserves every original row and appends these column groups:
- **Original job fields:** `job_id`, `title`, `company`, `salary`, `experience`, `description`, `apply_url`, `source`
- **Salary normalization fields (`salary_*`):** `salary_min`, `salary_max`, `salary_currency`, `salary_period`, `salary_status`
- **Experience normalization fields (`experience_*`):** `experience_min_years`, `experience_max_years`, `experience_status`
- **Validation fields:** `validation_status`, `errors`, `warnings`, `suspicious_indicators`
- **Duplicate fields:** `duplicate_status`, `duplicate_group_id`, `duplicate_of_row`, `duplicate_reason`
- **AI classification fields:** `job_category`, `secondary_categories`, `required_skills`, `experience_level`, `work_mode`, `confidence_score`, `classification_reason`, `classification_status`
- **Review fields:** `review_status`, `review_reason`, `human_decision`

## Execution Report (`execution_report.json`)

The JSON report records:
- **Run status and record counts:** `run_timestamp`, `run_status` (`success`, `completed_with_warnings`, or `failed`), `input_file`, `total_input_records`, `total_processed_records`, `verified_count`, `needs_human_review_count`, `rejected_count`, `confirmed_duplicates_count`, `possible_duplicates_count`, `validation_error_count`, and `validation_warning_count`.
- **Classification accounting:** `classification_attempt_count`, `classification_skipped_count`, `classification_success_count`, `classification_needs_review_count`, and `classification_failure_count`.
- **Execution & configuration metadata:** `processing_duration_seconds` and `api_key_configured` (boolean only; never logs or stores keys).
- **Estimated manual screening time saved:**

  ```text
  (verified_count + rejected_count) * baseline_minutes_per_listing
  ```

  This figure is explicitly labeled in `execution_report.json` as an **estimate, not measured productivity**, and excludes `needs_human_review_count` because those listings still require human review.

## Human-in-the-Loop Safeguards & Duplicate Behaviour

- **Suspicious phrases trigger review, not fraud verdicts:** Phrases such as `"registration fee"` or `"pay to apply"` route listings to `needs_human_review.csv`; they do not automatically label a listing fraudulent.
- **Failed AI classifications go to human review:** Missing API keys, network/API errors, or malformed Gemini responses mark rows `classification_status = "failed"` (without inventing categories) and route them to `needs_human_review.csv`.
- **Confidence is model-reported:** `confidence_score` is a model-reported heuristic score in `[0.0, 1.0]`, not a statistically calibrated probability.
- **Confirmed duplicates:** The first occurrence stays eligible for verification (`duplicate_status = "unique"`), while subsequent matches by `job_id` or normalized `apply_url` are rejected (`rejected_jobs.csv`) with an explicit duplicate reason (never labeled fraudulent). Both records carry the same `duplicate_group_id` (e.g., `DUP-0001`), and `duplicate_of_row` stores the zero-based input position of the primary record (blank when not a duplicate of an earlier row).

## Inspecting Generated Outputs Locally

```powershell
# View the execution report summary
Get-Content data/output/execution_report.json

# Inspect rejected listings and duplicate references
.venv\Scripts\python.exe -c "import pandas as pd; print(pd.read_csv('data/output/rejected_jobs.csv')[['job_id', 'duplicate_status', 'duplicate_of_row', 'review_status', 'review_reason']])"
```

## Known Limitations

- **Sequential AI calls:** Eligible listings are classified sequentially one request at a time; large feeds incur linear API latency.
- **Model and input sensitivity:** Classification quality depends on the configured Gemini model and the completeness of job titles/descriptions in the input CSV.
- **Deterministic text matching for duplicates:** Title/company matching uses normalized text equality rather than fuzzy or semantic similarity.
- **CSV-only interface:** Output and review queues are CSV/JSON-based; no interactive review dashboard is implemented in `dashboard/` yet.
- **Offline mocked tests:** The automated `pytest` suite mocks Gemini API responses to stay fast and deterministic, so passing unit tests do not measure live Gemini classification accuracy.
