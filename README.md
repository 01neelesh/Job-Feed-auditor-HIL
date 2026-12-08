# Job-Feed-Auditor-HIL

Human-in-the-Loop (HIL) job feed auditing pipeline and review dashboard.

## Project Structure

```text
Job-Feed-Auditor-HIL/
├── data/
│   ├── input/          # Raw job feed files to audit
│   └── output/         # Audited results and exported reports
├── src/
│   └── __init__.py     # Core application package
├── tests/              # Automated unit and integration tests
├── dashboard/          # Human-in-the-loop review dashboard
├── main.py             # Application entry point
├── requirements.txt    # Python dependencies
├── .env.example        # Sample environment configuration
└── README.md           # Project documentation
```

## Getting Started

1. **Create and activate a virtual environment**

   ```bash
   python -m venv .venv
   # Windows (PowerShell)
   .venv\Scripts\Activate.ps1
   # macOS / Linux
   source .venv/bin/activate
   ```

2. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables**

   Copy `.env.example` to `.env` and update values as needed:

   ```bash
   cp .env.example .env
   ```

4. **Run the application**

   ```bash
   python main.py
   ```
