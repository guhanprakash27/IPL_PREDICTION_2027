"""Master pipeline runner for IPL 2027 Orange Cap Prediction.

Executes all stages sequentially:
  1. 01_inspect_data.py   -> Schema, coverage, and data quality audit
  2. 02_eda_analysis.py   -> Historical IPL, Orange Cap winners, & 2022–2026 form EDA + 5 charts
  3. 03_train_validate.py -> Zero-leakage features, VIF, & chronological MLR validation + 3 charts
  4. 04_predict_2027.py   -> IPL 2027 predictions, Top 10 ranking, 2 charts, & REPORT.md

Usage (from project root):
    .\\.venv\\Scripts\\python.exe run_all.py
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STAGES = [
    ("Stage 0: Dataset Inspection", "01_inspect_data.py"),
    ("Stages 1–3: Historical & Orange Cap EDA", "02_eda_analysis.py"),
    ("Stages 4–6: Feature Selection & MLR Validation", "03_train_validate.py"),
    ("Stages 7–8: IPL 2027 Prediction & Final Report", "04_predict_2027.py"),
]


def main():
    t0 = time.time()
    print("=" * 80)
    print("IPL 2027 ORANGE CAP PREDICTION — MASTER PIPELINE")
    print("=" * 80)

    for label, script in STAGES:
        print(f"\n>>> Running {label} ({script}) ...")
        st = time.time()
        res = subprocess.run([sys.executable, str(ROOT / script)], cwd=str(ROOT), check=False)
        if res.returncode != 0:
            print(f"ERROR: {script} exited with code {res.returncode}")
            sys.exit(res.returncode)
        print(f"<<< Finished {script} in {time.time() - st:.1f}s")

    print("\n" + "=" * 80)
    print(f"ALL STAGES COMPLETED SUCCESSFULLY IN {time.time() - t0:.1f}s")
    print("Outputs:")
    print("  - Final Report : REPORT.md")
    print("  - Tables       : outputs/tables/")
    print("  - Charts (10)  : outputs/charts/")
    print("=" * 80)


if __name__ == "__main__":
    main()
