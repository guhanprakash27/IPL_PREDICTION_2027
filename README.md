# IPL 2027 Purple Cap Prediction Using Machine Learning

A reproducible, zero-leakage cricket analytics and machine learning pipeline that analyzes **19 IPL seasons (2008–2026)** of ball-by-ball bowling data to predict the **IPL 2027 Purple Cap** winner, top 10 wicket-takers, prediction uncertainty bands, and a publication-grade 12-page PDF report.

## Project Structure

```text
IPL_PURPLE_CAP_PREDICTION/
├── data/
│   ├── raw/                  # Place IPL.csv here
│   └── processed/            # Cleaned bowling tables & ML datasets
├── notebooks/
│   └── exploratory_analysis.ipynb
├── src/
│   ├── cricket_utils.py      # Shared domain rules & franchise mapping
│   ├── data_inspection.py    # Schema, missingness, duplicates, bowling rule audit
│   ├── data_preprocessing.py # Super-over exclusion, maidens, phase splits, aggregation
│   ├── eda_analysis.py       # 19-season historical bowling EDA tables
│   ├── feature_engineering.py# Strictly pre-season (<= T-1) feature engineering & VIF
│   ├── model_validation.py   # Expanding-window walk-forward validation & ablations
│   ├── train_models.py       # Final model fitting, coefficients & permutation importance
│   ├── predict_2027.py       # Verified 2027 squads, Top 10 predictions & uncertainty
│   ├── visualization.py      # 12 publication-quality cricket analytics charts
│   └── report_generator.py   # ReportLab 12-page PDF + dynamic REPORT.md generator
├── outputs/
│   ├── charts/               # PNG charts (300 DPI)
│   ├── tables/               # Audit, EDA, validation & coefficient CSV/JSONs
│   ├── predictions/          # IPL 2027 Top 10 & full eligible rankings
│   └── IPL_2027_Purple_Cap_Prediction_Report.pdf
├── models/                   # Persisted joblib models & metadata JSON
├── config.py                 # Central paths, rules, constants & color palette
├── requirements.txt
├── run_all.py                # One-command end-to-end runner
└── REPORT.md                 # Auto-generated markdown summary
```

## Quick Start

```powershell
.\.venv\Scripts\python.exe run_all.py
```

## Methodology Highlights

- **Official Purple Cap Rules:** Excludes Super Overs (`innings > 2`), credits only bowler-awarded dismissals (`bowled`, `caught`, `caught and bowled`, `lbw`, `stumped`, `hit wicket`), excludes wides/no-balls from legal balls, and separates overthrow/running 4s & 6s.
- **Canonical Franchise Mapping:** Merges historical rebrands (`Delhi Daredevils -> Delhi Capitals`, `Kings XI Punjab -> Punjab Kings`, `Royal Challengers Bangalore -> Royal Challengers Bengaluru`, `Deccan Chargers -> Sunrisers Hyderabad`, `Rising Pune Supergiants -> Rising Pune Supergiant`).
- **Zero Data Leakage:** Features for predicting season `T` strictly use seasons `<= T-1`. Injured/low-appearance bowlers in test season `T` are *not* filtered out, preserving honest real-world forecasting error.
- **Chronological Walk-Forward Validation:** Expanding-window tests across `2019–2026` (8 seasons) and `2022–2026` (5 recent seasons) comparing Baseline, Linear Regression (MLR), Ridge Regression, Random Forest, Gradient Boosting, and XGBoost.
- **Uncertainty Quantification:** Every IPL 2027 prediction includes a realistic `±1 Historical Walk-Forward RMSE` band.
