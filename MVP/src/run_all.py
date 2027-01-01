"""
run_all.py
==========
Single reproducible entry point for the entire IPL All-Time Best MVP
Analysis (2008-2026) pipeline:
  1. build_dataset.py   -> raw, clean, and season-context CSVs
  2. analysis.py        -> metrics, rankings, sensitivity & Monte Carlo CSVs
  3. visualizations.py  -> 10 high-DPI Matplotlib/Seaborn charts
  4. generate_report.py -> comprehensive 17-chapter PDF report
"""

import subprocess
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
SCRIPTS = [
    "build_dataset.py",
    "analysis.py",
    "visualizations.py",
    "generate_report.py",
]


def main():
    for script in SCRIPTS:
        print(f"\n{'=' * 65}\nRunning {script} ...\n{'=' * 65}")
        res = subprocess.run([sys.executable, str(SRC_DIR / script)], check=True)
        if res.returncode != 0:
            sys.exit(res.returncode)
    print("\nPipeline completed successfully! All deliverables generated.")


if __name__ == "__main__":
    main()
