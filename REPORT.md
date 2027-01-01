# IPL 2027 Purple Cap Prediction — Auto-Generated Report Summary

- **Prepared on:** December 30, 2026 (post Dec 16, 2026 IPL 2027 Mini-Auction)
- **Dataset:** `295,732` deliveries × `64` columns across `1,243` matches (`2008–2026`)
- **Selected Model:** `Ridge Regression` (6 features, zero data leakage)
- **Walk-Forward Metrics (2019–2026):** MAE = `4.688` | RMSE = `5.997` | R² = `0.225` | Spearman ρ = `0.496` | Top-10 Overlap = `4.38/10`
- **Top Predicted Winner:** **B Kumar (Royal Challengers Bengaluru)** — `15.21` predicted wickets (`±1 RMSE: 9.2–21.2`)
- **Surprise Contender:** **JJ Bumrah (MI)** — predicted `#15` (`11.28` wkts)
- **Most Consistent Bowler (2022–2026):** **SP Narine (KKR)** — `12.8` avg wkts across `5` seasons (CV `0.250`)

## Top 10 IPL 2027 Purple Cap Predictions

| Rank | Player | IPL 2027 Team | Predicted Wickets | Range (±1 RMSE) | 2026 Wickets | 3Y Avg | Economy | Strike Rate | Status |
|---:|---|---|---:|---|---:|---:|---:|---:|---|
| 1 | B Kumar | Royal Challengers Bengaluru | 15.21 | 9.2–21.2 | 28 | 18.7 | 7.95 | 13.5 | Retained (RCB) |
| 2 | JC Archer | Rajasthan Royals | 14.90 | 8.9–20.9 | 25 | 18.0 | 9.32 | 14.4 | Retained (RR) |
| 3 | Mohammed Siraj | Gujarat Titans | 14.60 | 8.6–20.6 | 19 | 16.7 | 9.06 | 19.6 | Retained (GT) |
| 4 | K Rabada | Gujarat Titans | 14.47 | 8.5–20.5 | 29 | 14.0 | 9.68 | 13.4 | Retained (GT) |
| 5 | JR Hazlewood | Royal Challengers Bengaluru | 13.61 | 7.6–19.6 | 15 | 18.5 | 9.59 | 20.6 | Retained (RCB) |
| 6 | E Malinga | Sunrisers Hyderabad | 13.12 | 7.1–19.1 | 20 | 16.5 | 9.33 | 16.3 | Retained (SRH) |
| 7 | Arshdeep Singh | Mumbai Indians | 13.01 | 7.0–19.0 | 14 | 18.0 | 10.21 | 22.7 | Traded in (MI from PBKS) |
| 8 | SP Narine | Kolkata Knight Riders | 12.84 | 6.8–18.8 | 15 | 14.7 | 6.65 | 20.4 | Retained (KKR) |
| 9 | M Prasidh Krishna | Gujarat Titans | 12.46 | 6.5–18.5 | 16 | 20.5 | 10.44 | 14.6 | Retained (GT) |
| 10 | Rashid Khan | Gujarat Titans | 12.34 | 6.3–18.3 | 21 | 13.3 | 9.08 | 16.2 | Retained (GT) |

## Walk-Forward Model Comparison (2019–2026)

| Model | Features | MAE | RMSE | R² | Spearman ρ | Top-10 Overlap | Winner in Top 10 |
|---|---:|---:|---:|---:|---:|---:|---|
| Ridge Regression | 6 | 4.688 | 5.997 | 0.225 | 0.496 | 4.38/10 | 4/8 |
| Linear Regression (MLR) | 6 | 4.682 | 5.999 | 0.225 | 0.497 | 4.38/10 | 4/8 |
| Random Forest | 6 | 4.675 | 6.000 | 0.224 | 0.489 | 4.25/10 | 4/8 |
| XGBoost | 6 | 4.679 | 6.005 | 0.223 | 0.491 | 3.75/10 | 4/8 |
| Gradient Boosting | 6 | 4.693 | 6.017 | 0.220 | 0.489 | 4.00/10 | 4/8 |
| Baseline (Prev Wickets) | 1 | 4.876 | 6.193 | 0.174 | 0.441 | 4.00/10 | 3/8 |

## Reproducibility

```powershell
.\.venv\Scripts\python.exe run_all.py
```

Full PDF Report: `outputs/IPL_2027_Purple_Cap_Prediction_Report.pdf`