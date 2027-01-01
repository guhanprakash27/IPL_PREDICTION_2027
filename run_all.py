"""End-to-end deterministic runner for the IPL 2027 Purple Cap Prediction pipeline."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

STAGES = [
    ("1. Dataset Inspection", "src/data_inspection.py"),
    ("2. Preprocessing & Bowling Aggregation", "src/data_preprocessing.py"),
    ("3. Exploratory Data Analysis (EDA)", "src/eda_analysis.py"),
    ("4. Feature Engineering (Zero Leakage)", "src/feature_engineering.py"),
    ("5. Walk-Forward Model Validation", "src/model_validation.py"),
    ("6. Final Model Training", "src/train_models.py"),
    ("7. IPL 2027 Predictions", "src/predict_2027.py"),
    ("8. Visualizations (12 Charts)", "src/visualization.py"),
    ("9. Final PDF & Markdown Report", "src/report_generator.py"),
]


def main() -> None:
    print("=" * 72)
    print("  IPL 2027 PURPLE CAP PREDICTION — FULL REPRODUCIBLE PIPELINE")
    print("=" * 72)
    t_all = time.perf_counter()

    for label, rel_script in STAGES:
        script_path = ROOT / rel_script
        if not script_path.exists():
            print(f"[ERROR] Missing stage script: {script_path}", file=sys.stderr)
            sys.exit(1)
        print(f"\n>>> Running {label} ({rel_script}) ...")
        t0 = time.perf_counter()
        result = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=str(ROOT),
            check=False,
        )
        dt = time.perf_counter() - t0
        if result.returncode != 0:
            print(f"[FAILED] {label} exited with code {result.returncode} after {dt:.1f}s", file=sys.stderr)
            sys.exit(result.returncode)
        print(f"<<< Completed {label} in {dt:.1f}s")

    total = time.perf_counter() - t_all
    print("\n" + "=" * 72)
    print(f"  PIPELINE FINISHED SUCCESSFULLY IN {total:.1f}s")
    print("  Report PDF: outputs/IPL_2027_Purple_Cap_Prediction_Report.pdf")
    print("  Summary MD: REPORT.md")
    print("=" * 72)


if __name__ == "__main__":
    main()
