# IPL 2027 Orange Cap Prediction Using Multiple Linear Regression

**Central Question:** *Based on historical IPL batting performance and recent player form, who is most likely to score the highest number of runs in IPL 2027?*

**Predicted IPL 2027 Orange Cap Winner:** **B Sai Sudharsan (Gujarat Titans)** — **547.4 predicted runs** (±1 RMSE range: 413–681).

> **Important Distinction:** All 2027 figures below are statistical **predictions** produced by a Multiple Linear Regression model trained on historical IPL data (2008–2026), **not** actual IPL 2027 outcomes.

---

## 1. Dataset Audit & Data Quality (Stage 0)

- **Source files verified:** `data/matches.csv` (**1,243 matches**, 20 columns, 19 seasons 2008–2026) and `data/deliveries.csv` (**295,732 deliveries**, 24 columns).
- **Integrity checks:** 0 duplicate `match_id`s, 0 unmatched IDs between files, 0 runs off wides (`wide_runs > 0 & batsman_run > 0`), `is_boundary` matches `batsman_run in {4, 6}` with `non_boundary == False` (29 overthrow/all-run 4s/6s cleanly excluded from boundary counts).
- **Super over rule:** 175 super-over deliveries (`is_super_over == True` / `innings > 2`) were excluded to match official IPL Orange Cap accounting.
- **Franchise rebrands normalized:** `Delhi Daredevils → Delhi Capitals`, `Kings XI Punjab → Punjab Kings`, `Royal Challengers Bangalore → Royal Challengers Bengaluru`, `Rising Pune Supergiants → Rising Pune Supergiant`, `Deccan Chargers → Sunrisers Hyderabad`.
- **Critical data limitation discovered:** `deliveries.csv` does **not** include wicket/dismissal columns (`player_dismissed`, `dismissal_kind`, `is_wicket`). Rather than inventing missing statistics, official **batting average**, **not-outs**, and **dismissal frequency** are omitted. We substitute exact, verifiable ball-by-ball measures:
  - **Runs per Innings** (`runs / innings`) — exact scoring output per opportunity.
  - **Average Balls Faced per Innings** (`balls_faced / innings`, excluding wides) — exact crease-occupation/survival proxy.
  - **Exact Batting Entry Position (1–11)** — reconstructed chronologically from first appearance as striker or non-striker.

---

## 2. Historical IPL Performance Analysis (Stage 1: 2008–2026)

- **Scale:** 1,243 matches, 2,959 player-seasons, 738 unique batters.
- **Scoring-Era Inflation:**
  - **2008–2022:** 311.7 avg total runs/match | League SR **128.5**
  - **2023–2026 (Impact Player / High-Scoring Era):** **360.5** avg total runs/match (+48.8) | League SR **150.3** (+21.8)
  - This structural shift justifies including prior-season scoring environment (`env_avg_runs_match`) in the regression model.

![Era Scoring Evolution](outputs/charts/02_era_scoring_evolution.png)

---

## 3. Historical Orange Cap Winner Analysis (Stage 2: 2008–2026)

| Season | Player | Team | Inn | Runs | R/Inn | SR | 4s | 6s | 50s | 100s | HS | Margin |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2008 | SE Marsh | PBKS | 11 | 616 | 56.0 | 139.7 | 59 | 26 | 5 | 1 | 115 | 82 |
| 2009 | ML Hayden | CSK | 12 | 572 | 47.7 | 144.8 | 60 | 22 | 5 | 0 | 89 | 77 |
| 2010 | SR Tendulkar | MI | 15 | 618 | 41.2 | 132.6 | 86 | 3 | 5 | 0 | 89 | 46 |
| 2011 | CH Gayle | RCB | 12 | 608 | 50.7 | 183.1 | 56 | 44 | 3 | 2 | 107 | 51 |
| 2012 | CH Gayle | RCB | 14 | 733 | 52.4 | 160.7 | 46 | 59 | 7 | 1 | 128 | 143 |
| 2013 | MEK Hussey | CSK | 17 | 733 | 43.1 | 129.5 | 81 | 17 | 6 | 0 | 95 | 25 |
| 2014 | RV Uthappa | KKR | 16 | 660 | 41.2 | 137.8 | 74 | 18 | 5 | 0 | 83 | 94 |
| 2015 | DA Warner | SRH | 14 | 562 | 40.1 | 156.5 | 65 | 21 | 7 | 0 | 91 | 22 |
| 2016 | V Kohli | RCB | 16 | 973 | 60.8 | 152.0 | 83 | 38 | 7 | 4 | 113 | 125 |
| 2017 | DA Warner | SRH | 14 | 641 | 45.8 | 141.8 | 63 | 26 | 4 | 1 | 126 | 143 |
| 2018 | KS Williamson | SRH | 17 | 735 | 43.2 | 142.4 | 63 | 28 | 8 | 0 | 84 | 51 |
| 2019 | DA Warner | SRH | 12 | 692 | 57.7 | 143.9 | 57 | 21 | 8 | 1 | 100 | 99 |
| 2020 | KL Rahul | PBKS | 14 | 670 | 47.9 | 129.3 | 58 | 23 | 5 | 1 | 132 | 52 |
| 2021 | RD Gaikwad | CSK | 16 | 635 | 39.7 | 136.3 | 64 | 23 | 4 | 1 | 101 | 2 |
| 2022 | JC Buttler | RR | 17 | 863 | 50.8 | 149.1 | 83 | 45 | 4 | 4 | 116 | 247 |
| 2023 | Shubman Gill | GT | 17 | 890 | 52.4 | 157.8 | 85 | 33 | 4 | 3 | 129 | 160 |
| 2024 | V Kohli | RCB | 15 | 741 | 49.4 | 154.7 | 62 | 38 | 5 | 1 | 113 | 158 |
| 2025 | B Sai Sudharsan | GT | 15 | 759 | 50.6 | 156.2 | 88 | 21 | 6 | 1 | 108 | 42 |
| 2026 | V Suryavanshi | RR | 16 | 776 | 48.5 | 237.3 | 63 | 72 | 5 | 1 | 103 | 44 |

### What Separates Orange Cap Winners from Other Batters?

| Group | N | Avg Runs | Inn | R/Inn | Balls/Inn | SR | 50+ Scores | Top-Score % | Bat Pos |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Orange Cap (#1) | 19 | 709.32 | 14.74 | 48.37 | 32.32 | 151.87 | 6.58 | 15.20 | 1.53 |
| Contenders (#2–#10) | 171 | 510.10 | 14.85 | 34.57 | 24.30 | 143.51 | 4.13 | 17.74 | 2.50 |
| Other Regulars (#11+, ≥6 inn) | 1172 | 208.89 | 10.31 | 19.33 | 14.55 | 131.76 | 1.02 | 29.11 | 4.59 |

**Cricketing Takeaways:**
- Winning the Orange Cap is **not** simply about playing more innings than other stars — winners average **14.74 innings**, virtually identical to #2–#10 contenders (**14.85**).
- What separates winners is **top-order opportunity** (mean batting entry **1.53** vs **2.50** for #2–#10 and **4.59** for #11+), **sustained crease occupation** (**32.3 balls/inn**), and **relentless consistency** (**6.58 scores of 50+** per season).
- Winners rely **less** on a single freak score (**15.2%** of seasonal runs from their highest score vs **17.7%** for #2–#10 and **29.1%** for other regulars).

![Orange Cap Winning Runs](outputs/charts/01_orange_cap_winning_runs.png)

![Orange Cap vs Contenders](outputs/charts/03_orange_cap_vs_contenders.png)

![Runs vs Strike Rate and Runs per Innings](outputs/charts/04_runs_vs_sr_and_rpi.png)

---

## 4. Recent Player Form Analysis (Stage 3: 2022–2026)

Top 12 run-scorers over the most recent five IPL seasons:

| Player | 2026 Team | Sns | Inn | Runs | R/Inn | SR | Bdy% | 50+ | Trend (runs/yr) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Shubman Gill | GT | 5 | 76 | 3181 | 41.9 | 152.6 | 60.7 | 27 | +25.8 |
| V Kohli | RCB | 5 | 76 | 3053 | 40.2 | 146.0 | 59.9 | 30 | +68.6 |
| JC Buttler | GT | 5 | 72 | 2678 | 37.2 | 149.5 | 66.5 | 23 | -52.8 |
| KL Rahul | DC | 5 | 64 | 2542 | 39.7 | 142.9 | 60.3 | 22 | +21.9 |
| B Sai Sudharsan | GT | 5 | 57 | 2515 | 44.1 | 149.2 | 60.6 | 23 | +155.1 |
| YBK Jaiswal | RR | 5 | 69 | 2304 | 33.4 | 155.2 | 73.4 | 19 | +27.2 |
| SA Yadav | MI | 5 | 64 | 2240 | 35.0 | 164.9 | 68.9 | 20 | +4.6 |
| Ishan Kishan | SRH | 5 | 71 | 2148 | 30.3 | 148.9 | 68.0 | 15 | +26.8 |
| Abhishek Sharma | SRH | 5 | 69 | 2138 | 31.0 | 175.8 | 75.8 | 15 | +48.7 |
| SV Samson | CSK | 5 | 69 | 2113 | 30.6 | 152.6 | 68.6 | 14 | -3.9 |
| H Klaasen | SRH | 4 | 54 | 2038 | 37.7 | 169.1 | 62.7 | 15 | +53.6 |
| RD Gaikwad | CSK | 5 | 62 | 2000 | 32.3 | 137.2 | 59.4 | 16 | -53.0 |

- **Sustained volume leaders:** `Shubman Gill` (3,181 runs), `V Kohli` (3,053), `JC Buttler` (2,678), `KL Rahul` (2,542), and `B Sai Sudharsan` (2,515) dominate the five-year era.
- **Fastest upward trend:** `B Sai Sudharsan` (+155.1 runs/year slope), followed by `V Kohli` (+68.6/yr) and `H Klaasen` (+53.6/yr).
- **2026 breakout outlier:** `V Suryavanshi` exploded for 776 runs in 16 innings at an extraordinary **SR of 237.3** with **72 sixes** (surpassing Chris Gayle's 2012 record of 59).

![Recent Form Trends 2022-2026](outputs/charts/05_recent_form_trends_2022_2026.png)

---

## 5. Feature Selection & Multiple Linear Regression (Stages 4–6)

### Modelling Rules (Zero Leakage)
- Every observation `(player, target season T)` uses **strictly pre-season statistics from seasons `< T`**.
- **Eligibility threshold:** Players with `prev_innings >= 3` in season `T-1` (`n = 1,478` historical transitions from 2009→2026). This filters out ultra-noisy 1–2 innings cameos/tailenders while retaining all genuine batters and regular all-rounders.
- **No future-peeking:** Validation/test sets do **not** filter players on target-season innings — injury-shortened seasons remain inside the error calculation honestly.

### Correlation & Multicollinearity Selection

![Feature Correlations](outputs/charts/06_feature_correlations.png)

### Model & Recency-Weighting Comparison (Expanding-Window Walk-Forward, 2022–2026)

| Model | k | Training Weights | MAE | RMSE | R² | Top-10 Overlap | Spearman ρ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline (SLR: prev_runs) | 1 | equal (2009+) | 107.6 | 143.7 | 0.420 | 3.4 | 0.709 |
| Compact Core (5 features) | 5 | equal (2009+) | 98.3 | 134.5 | 0.492 | 4.4 | 0.735 |
| Selected Cricket MLR (7 features) | 7 | equal (2009+) | 98.2 | 134.0 | 0.496 | 5.0 | 0.741 |
| Selected + Momentum (8 features) | 8 | equal (2009+) | 98.3 | 134.0 | 0.496 | 5.0 | 0.740 |
| Kitchen-Sink (13 features) | 13 | equal (2009+) | 98.8 | 133.1 | 0.503 | 4.8 | 0.747 |
| Selected Cricket MLR (7 features) | 7 | exp_decay=0.90 | 98.4 | 134.2 | 0.494 | 5.0 | 0.741 |
| Selected Cricket MLR (7 features) | 7 | exp_decay=0.80 | 98.9 | 134.7 | 0.490 | 5.0 | 0.741 |
| Selected Cricket MLR (7 features) | 7 | recent window (2016+) | 99.1 | 134.9 | 0.490 | 4.8 | 0.738 |

**Why we chose `Selected Cricket MLR (7 features)` with equal historical weights (2009+):**
1. Cuts **MAE** from **107.6 runs** (single-variable baseline) to **98.2 runs** (−9.4 runs) and boosts **R²** from **0.420 → 0.496**.
2. Achieves the **highest Top-10 contender overlap (5.0/10)** — beating both the 5-feature compact set (4.4/10) and the 13-feature kitchen-sink model (4.8/10), proving parsimony beats dumping redundant variables.
3. **Empirically testing recency weights** (`exp_decay=0.90`, `exp_decay=0.80`, and `2016+` window) showed **slightly worse** generalization than equal weights across 2009+ (`n = 1,478`), because more historical transitions stabilize coefficient estimates while `env_avg_runs_match` already adjusts for scoring-era inflation.

### Regression Equation & Coefficients (Trained on 2009–2026, n = 1,478)

```text
Predicted_Runs = 61.4470 +2.9225 × `prev_runs_per_inn` +2.8937 × `prev_innings` +0.2098 × `prev_strike_rate` -16.1897 × `prev_bat_pos` +0.3947 × `recent_avg_runs_3y` -1.0499 × `prev_boundary_pct` +0.2730 × `env_avg_runs_match`
```

| Feature | Coef (b) | Std Beta | Mean | Std Dev | VIF |
| --- | --- | --- | --- | --- | --- |
| prev_runs_per_inn | 2.923 | 32.060 | 19.145 | 10.970 | 4.281 |
| prev_innings | 2.894 | 12.223 | 9.367 | 4.224 | 2.763 |
| prev_strike_rate | 0.210 | 6.660 | 127.833 | 31.744 | 3.054 |
| prev_bat_pos | -16.190 | -41.017 | 4.949 | 2.533 | 3.029 |
| recent_avg_runs_3y | 0.395 | 58.729 | 197.549 | 148.807 | 5.159 |
| prev_boundary_pct | -1.050 | -17.103 | 55.974 | 16.290 | 2.709 |
| env_avg_runs_match | 0.273 | 5.901 | 320.261 | 21.612 | 1.124 |
| INTERCEPT | 61.447 | — | — | — | — |

**Cricketing Meaning of Each Coefficient:**
- **`recent_avg_runs_3y` (+0.3947, Std β = 58.7):** Strongest overall driver — rewards proven, multi-season run-accumulators over one-season spikes.
- **`prev_bat_pos` (-16.1897, Std β = -41.0):** Dropping one slot lower in the batting order costs ~16.2 predicted runs/season; openers get maximum balls to build 600+ run seasons.
- **`prev_runs_per_inn` (+2.9225, Std β = 32.1):** Captures immediate per-innings scoring output (our exact substitute for unavailable batting average).
- **`prev_innings` (+2.8937):** Each extra innings played in the prior season signals trust/availability and adds ~2.9 predicted runs.
- **`prev_strike_rate` (+0.2098):** Higher scoring tempo modestly lifts total seasonal runs when batting position and output are held equal.
- **`prev_boundary_pct` (-1.0499):** *Crucial cricketing subtlety!* Holding **runs/innings, strike rate, and batting position fixed**, relying heavily on boundaries (rather than rotating strike with 1s and 2s) correlates with *lower* next-season repeatability — boundary-heavy outliers carry higher dismissal variance and mean-revert more than balanced accumulators. (Correlation ≠ causation; this reflects risk/sustainability in T20 batting.)
- **`env_avg_runs_match` (+0.2730):** Captures league-wide scoring inflation across eras (+0.27 predicted runs per +1 league run/match).
- **VIF check:** All VIFs are between **1.12 and 5.16** (healthy; well below the textbook multicollinearity concern threshold of 10).

---

## 6. Chronological Validation Results (2022–2026 Walk-Forward)

- **Overall Walk-Forward (2022–2026):** MAE = **98.20 runs** | MSE = **17954.3** | RMSE = **133.99 runs** | R² = **0.4961** | Mean Top-10 Overlap = **5.0/10** | Mean Spearman ρ = **0.741**
- **Meaning in cricket terms:** On average, a player's actual seasonal run total lands within ~**98 runs** of the prediction (MAE), with larger misses (RMSE ~**134 runs**) driven primarily by injury-shortened seasons and breakout surges. The model explains roughly **50%** of next-season run variance using purely pre-season statistics.

| Season | N | MAE | RMSE | R² | Spearman ρ | Top-10 Overlap | Actual Orange Cap | Pred Rank |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2022 | 77 | 99.1 | 135.8 | 0.380 | 0.686 | 5/10 | JC Buttler | 17 |
| 2023 | 92 | 95.6 | 135.1 | 0.538 | 0.821 | 6/10 | Shubman Gill | 5 |
| 2024 | 93 | 104.5 | 138.5 | 0.360 | 0.635 | 3/10 | V Kohli | 4 |
| 2025 | 94 | 98.8 | 135.4 | 0.506 | 0.755 | 6/10 | B Sai Sudharsan | 10 |
| 2026 | 93 | 93.2 | 125.1 | 0.606 | 0.808 | 5/10 | V Suryavanshi | 29 |

*Note: Fixed chronological holdout check (Train 2009–2022, Test 2023–2026) achieved MAE = 97.8, RMSE = 133.7, R² = 0.514 — confirming stability.*

### 2026 Backtest Example (Trained Only on ≤2025 Data)

| Player | 2025 Runs | 2025 Inn | Pred 2026 | Actual 2026 | Actual Rank | Error |
| --- | --- | --- | --- | --- | --- | --- |
| V Kohli | 657 | 15 | 524.9 | 675 | 4 | +150.1 |
| Shubman Gill | 650 | 15 | 514.4 | 732 | 2 | +217.6 |
| B Sai Sudharsan | 759 | 15 | 506.9 | 722 | 3 | +215.1 |
| YBK Jaiswal | 559 | 14 | 462.9 | 427 | 19 | -35.9 |
| Priyansh Arya | 545 | 18 | 453.0 | 364 | 23 | -89.0 |
| SA Yadav | 717 | 16 | 447.6 | 270 | 41 | -177.6 |
| SS Iyer | 604 | 17 | 405.2 | 498 | 14 | +92.8 |
| KL Rahul | 539 | 13 | 402.2 | 593 | 7 | +190.8 |
| P Simran Singh | 599 | 18 | 401.6 | 510 | 12 | +108.4 |
| JC Buttler | 538 | 13 | 395.9 | 526 | 10 | +130.1 |

Notice how the model correctly flagged **Shubman Gill (#2 actual)**, **B Sai Sudharsan (#3 actual)**, **V Kohli (#4 actual)**, **KL Rahul (#7 actual)**, and **JC Buttler (#10 actual)** in its 2026 Top 10!

![Actual vs Predicted Runs](outputs/charts/07_actual_vs_predicted.png)

![Walk-Forward Validation & 2026 Backtest](outputs/charts/08_walkforward_top10_validation.png)

---

## 7. IPL 2027 Orange Cap Predictions (Stages 7–8)

### Top 10 Predicted Contenders (Eligible Players)

| Rank | Player | 2027 Team | Predicted Runs | ±1 RMSE Range | Participation Status | Key Performance Factors |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | B Sai Sudharsan | GT | 547.4 | 413–681 | Confirmed Retained (GT) | 2026: 722 runs (17 inn, SR 158.0, pos 1.0); 3Y avg: 669; Bdy%: 66.5% |
| 2 | V Kohli | RCB | 538.7 | 405–673 | Confirmed Retained (RCB) | 2026: 675 runs (16 inn, SR 165.8, pos 2.0); 3Y avg: 691; Bdy%: 65.5% |
| 3 | Shubman Gill | GT | 511.6 | 378–646 | Confirmed Retained (GT, Captain) | 2026: 732 runs (16 inn, SR 163.0, pos 2.0); 3Y avg: 603; Bdy%: 67.5% |
| 4 | KL Rahul | DC | 479.5 | 345–613 | Confirmed Retained (DC, Captain) | 2026: 593 runs (14 inn, SR 174.4, pos 1.8); 3Y avg: 551; Bdy%: 69.1% |
| 5 | V Suryavanshi | RR | 478.5 | 345–612 | Confirmed Retained (RR) | 2026: 776 runs (16 inn, SR 237.3, pos 2.0); 3Y avg: 514; Bdy%: 88.1% |
| 6 | Abhishek Sharma | SRH | 447.3 | 313–581 | Confirmed Retained (SRH) | 2026: 563 runs (15 inn, SR 204.7, pos 1.3); 3Y avg: 495; Bdy%: 81.3% |
| 7 | H Klaasen | SRH | 437.8 | 304–572 | Confirmed Retained (SRH) | 2026: 624 runs (15 inn, SR 160.0, pos 4.3); 3Y avg: 530; Bdy%: 60.6% |
| 8 | P Simran Singh | PBKS | 435.4 | 301–569 | Confirmed Retained (PBKS) | 2026: 510 runs (13 inn, SR 168.9, pos 1.9); 3Y avg: 481; Bdy%: 70.2% |
| 9 | SV Samson | CSK | 413.1 | 279–547 | Confirmed Retained (CSK) | 2026: 477 runs (14 inn, SR 165.6, pos 1.0); 3Y avg: 431; Bdy%: 74.6% |
| 10 | YBK Jaiswal | RR | 412.1 | 278–546 | Confirmed Retained (RR) | 2026: 427 runs (16 inn, SR 152.5, pos 1.0); 3Y avg: 474; Bdy%: 74.0% |

### Notable Players Excluded Due to Verified IPL 2027 Unavailability

| Player | 2026 Runs | 2026 Inn | Unfiltered Model Pred | Exclusion Reason |
| --- | --- | --- | --- | --- |
| MR Marsh | 563 | 13 | 426.2 | Excluded — Withdrew from IPL 2027 for PSL |
| TM Head | 410 | 15 | 390.0 | Excluded — Released / skipped IPL 2027 (workload) |
| AM Rahane | 335 | 14 | 342.7 | Excluded — Retired from IPL ahead of 2027 |

*(Squad assignments reflect verified retentions, trades, withdrawals, and retirements as of December 27, 2026, following the December 16, 2026 IPL 2027 mini-auction.)*

![IPL 2027 Top 10 Predictions](outputs/charts/09_ipl_2027_top10_predictions.png)

![IPL 2027 Factor Contributions](outputs/charts/10_ipl_2027_factor_contributions.png)

---

## 8. Final Cricketing Interpretation & Limitations

### Why `B Sai Sudharsan` Ranks #1
- **Profile:** 2026: 722 runs (17 inn, SR 158.0, pos 1.0); 3Y avg: 669; Bdy%: 66.5% — combining top-order batting entry, sustained multi-season run volume, strong scoring output per innings, and balanced boundary/strike-rotation sustainability.
- Because the **Orange Cap race is very tight** among the top tier (the gap between #1 and #3 is smaller than a single half-century, and far smaller than historical ±1 RMSE of ~134 runs), **`B Sai Sudharsan`, `#2 V Kohli`, and `#3 Shubman Gill` form a clear co-favourite tier** rather than a guaranteed winner.

### Key Limitations to Communicate Honestly
1. **No Dismissal Columns in Dataset:** Official batting average, not-outs, and dismissal frequency were unavailable in `deliveries.csv` and were not fabricated.
2. **Regression Shrinks Outliers & Breakouts:** Linear models excel at identifying consistent, established top-order contenders (`V Kohli`, `Shubman Gill`, `B Sai Sudharsan`) but structurally under-predict sudden breakout peaks (`JC Buttler` 2022, `V Suryavanshi` 2026) and extreme single-season strike-rate outliers.
3. **Unobserved Future Variables:** Injuries, team playoff runs (14 vs 16–17 matches), batting-order changes after trades/auctions, pitch/venue shifts, and Impact Player tactical changes during IPL 2027 cannot be known in advance.
4. **Conditional Participation:** Predictions assume each listed player plays a full healthy season in their expected batting role.

---

*Reproduce every table, chart, and this report by running:*
```powershell
.\.venv\Scripts\python.exe run_all.py
```
