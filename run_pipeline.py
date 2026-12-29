"""
END-TO-END BIG DATA, ML GOVERNANCE & STREAMING PIPELINE RUNNER
==============================================================
Executes the full reproducible build, governance benchmark, and automated test suite:
  1. `01_collect_data.py`     -> Bronze Layer (10k users CSV + 255k raw NDJSON logs)
  2. `02_process_bigdata.py`  -> Silver/Gold Layer (DuckDB clean ETL -> ZSTD Parquet)
  3. `03_train_ai_model.py`   -> Train & verify production Gradient Boosted AI model
  4. `08_benchmark_models.py` -> Benchmark HistGBDT vs. Random Forest vs. Logistic Regression
  5. `tests/test_pipeline.py` -> Automated Data Quality, Margin Logic & Streaming SLA tests

Usage:
    .venv/bin/python run_pipeline.py              # Run full build + tests
    .venv/bin/python run_pipeline.py --serve      # Run full build + tests, then launch CommerceIQ (:8050)
    .venv/bin/python run_pipeline.py --test-only  # Run automated verification suite only
"""

import argparse
from pathlib import Path
import subprocess
import sys


BASE_DIR = Path(__file__).parent
PIPELINE_STEPS = [
    ("Stage 1: Raw Data Collection (Bronze)", [sys.executable, str(BASE_DIR / "01_collect_data.py")]),
    ("Stage 2: DuckDB & Parquet ETL (Silver/Gold)", [sys.executable, str(BASE_DIR / "02_process_bigdata.py")]),
    ("Stage 3: Champion AI Model Training", [sys.executable, str(BASE_DIR / "03_train_ai_model.py")]),
    ("Stage 4: Multi-Model Governance Benchmark", [sys.executable, str(BASE_DIR / "08_benchmark_models.py")]),
]
TEST_CMD = [sys.executable, "-m", "unittest", "discover", "-s", str(BASE_DIR / "tests"), "-v"]
SERVE_CMD = [sys.executable, str(BASE_DIR / "06_dashboard_app.py")]


def run_step(label: str, cmd: list[str]) -> None:
    print("\n" + "=" * 76)
    print(f"▶ {label}")
    print("=" * 76)
    res = subprocess.run(cmd, check=False)
    if res.returncode != 0:
        print(f"\n❌ Pipeline halted at: {label} (exit code {res.returncode})")
        sys.exit(res.returncode)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build, benchmark, test, and serve the Big Data & AI suite.")
    parser.add_argument("--test-only", action="store_true", help="Run automated unit & SLA tests only")
    parser.add_argument("--serve", action="store_true", help="Start CommerceIQ web server (:8050) after checks pass")
    args = parser.parse_args()

    if not args.test_only:
        for label, cmd in PIPELINE_STEPS:
            run_step(label, cmd)

    run_step("Automated Verification Suite (Data Quality, Margin Guardrails & Stream SLA)", TEST_CMD)

    print("\n" + "=" * 76)
    print("✅ All Big Data, ML Governance, and Streaming SLA checks passed!")
    print("   Launch Executive Web Suite anytime: .venv/bin/python 06_dashboard_app.py")
    print("=" * 76)

    if args.serve:
        subprocess.run(SERVE_CMD, check=False)


if __name__ == "__main__":
    main()
