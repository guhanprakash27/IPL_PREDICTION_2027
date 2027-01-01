# IPL All-Time Best MVP Analysis (2008–2026)

A transparent, era-adjusted, fully reproducible Python analytics project comparing **all 19 official IPL season Most Valuable Player (MVP) / Man of the Tournament winners (2008–2026)** — and **no other players** — to answer:

> **Who delivered the greatest MVP-winning performance in IPL history?**

> This project is strictly retrospective. It does **not** predict the 2027 season, does **not** evaluate non-MVP players, and does **not** use unnecessary ML regression.

---

## Headline Findings

| Question | Result |
|---|---|
| **#1 Single MVP-Winning Season** | **Chris Gayle — 2011 (RCB)** (`67.46 / 100`) |
| **#2 Single MVP-Winning Season** | **Sunil Narine — 2024 (KKR)** (`60.85 / 100`) |
| **#3 Single MVP-Winning Season** | **Shane Watson — 2008 (RR)** (`54.82 / 100`) |
| **#4 Single MVP-Winning Season** | **Sunil Narine — 2012 (KKR)** (`49.83 / 100`) |
| **#5 Single MVP-Winning Season** | **Virat Kohli — 2016 (RCB)** (`47.63 / 100`) |
| **#1 Unique MVP Winner (Career Awards)** | **Sunil Narine (KKR)** — **3× MVP** (2012, 2018, 2024), cumulative score `154.82` |
| **Monte Carlo Stability (`10,000` draws)** | **Chris Gayle (2011)** ranked **#1 in `70.2%`** of simulations (`95.5%` Top 3) |
| **Total Seasons / Unique Winners** | `19` seasons / `15` unique players (`3` multi-time winners: Narine 3×, Watson 2×, Russell 2×) |

---

## Project Structure

```text
MVP/
├── data/
│   ├── ipl_mvp_winners_2008_2026_raw.csv     # Verified raw stats + source URLs + audit notes
│   ├── ipl_mvp_winners_2008_2026_clean.csv   # Cleaned, validated dataset + season context
│   └── ipl_season_context_2008_2026.csv      # Season avg RPO, Orange/Purple Caps, MVP era
├── src/
│   ├── build_dataset.py                      # Builds & arithmetically validates all CSVs
│   ├── analysis.py                           # Era-adjusted scoring, rankings & sensitivity tests
│   ├── visualizations.py                     # Generates 10 publication-grade charts (300 DPI)
│   ├── generate_report.py                    # Generates the 17-chapter PDF report
│   └── run_all.py                            # One-command full pipeline runner
├── notebooks/
│   └── ipl_mvp_analysis.ipynb                # Interactive Jupyter notebook walkthrough
├── visualizations/                           # 10 PNG charts (01_*.png – 10_*.png)
├── results/
│   ├── ranking_19_seasons.csv                # Full ranked table (Rank 1–19)
│   ├── ranking_unique_players.csv            # Unique players (15 players, 19 awards)
│   ├── repeated_winners_comparison.csv       # Narine (3×), Watson (2×), Russell (2×)
│   ├── sensitivity_analysis.csv              # Ranks across 8 deterministic schemes
│   ├── monte_carlo_stability.csv             # 10,000 Dirichlet weight simulations
│   ├── department_leaders.csv                # Leaders in each cricket category
│   ├── mvp_points_era_comparison.csv         # Official MVP pts separated by era regime
│   └── analysis_summary.json                 # Headline metrics snapshot
├── report/
│   └── IPL_All_Time_Best_MVP_Report_2008_2026.pdf
├── requirements.txt
└── README.md
```

---

## Methodology Overview

To compare 2008–2026 fairly across a **+32% surge in league scoring rate** (7.46 RPO in 2009 → 9.87 RPO in 2026), every winning season is evaluated on a symmetric **0–100 scale** across five transparent pillars:

```text
Composite Score = 0.35 × Batting + 0.35 × Bowling + 0.15 × Season Dominance
                + 0.10 × Team Impact + 0.05 × Fielding
```

- **Era normalization:** `Era Factor = ref_RPO / Season_Avg_RPO` (`ref_RPO = 8.375`).
- **Match normalization:** Per-match rates ensure 12-match campaigns (Gayle 2011, Stokes 2017) are fairly compared against 16–17 match campaigns. A **Total Season Volume** test (no per-match division) is also reported — Gayle (2011) still finishes #1 (`61.37` vs Narine 2024 `60.74`).
- **Three MVP points regimes kept strictly separate:**
  - `2008–2012`: Pre-points era (panel-selected Man of the Tournament).
  - `2013–2025`: Standard points system (`2.5/4`, `3.5/6`, `3.5/wkt`, `1.0/dot`, `2.5/c or st`, `1.0/RO`).
  - `2026`: Milestone-bonus system (added `+3` per fifty, `+7` per century — Sooryavanshi's `436.5` official points equals `414.5` under the pre-2026 formula).

---

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the entire reproducible pipeline
```bash
python src/run_all.py
```

### 3. Or run individual stages
```bash
python src/build_dataset.py
python src/analysis.py
python src/visualizations.py
python src/generate_report.py
```

All missing/unverified historical values (such as 2011 bowling dot balls and early-era run-outs) are explicitly recorded as `NaN` / `N/A` and never fabricated.
