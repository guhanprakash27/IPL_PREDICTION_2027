# IPL 2027 Orange Cap Prediction — Comprehensive Report (Results, Cricket Insights & Plain-English Guide to the ML/CS Nuances)

**Prepared on:** December 27, 2026 (after the December 16, 2026 IPL 2027 Mini-Auction)  
**Model:** Multiple Linear Regression (`Selected Cricket MLR`, 7 features)  
**Historical Data:** 19 IPL Seasons (2008–2026) — **1,243 matches** and **295,732 ball-by-ball deliveries**  
**Codebase:** Reproduce every table and chart anytime with `.\.venv\Scripts\python.exe run_all.py`

> **Plain-English Disclaimer:** Everything below for **IPL 2027** is a *statistical forecast* built only from information available before the season starts — **not** a guaranteed outcome. Cricket is unpredictable; injuries, team strategies, pitch changes, and breakout youngsters can flip any single season.

---

## Table of Contents
1. [Executive Summary — The Short Answer](#1-executive-summary--the-short-answer)
2. [What We Discovered About 19 Years of IPL Cricket (2008–2026)](#2-what-we-discovered-about-19-years-of-ipl-cricket-20082026)
3. [Who Actually Wins the Orange Cap? (Patterns & Surprises)](#3-who-actually-wins-the-orange-cap-patterns--surprises)
4. [Recent Form Landscape (2022–2026)](#4-recent-form-landscape-20222026)
5. [How Our Prediction Formula Works (No Math PhD Required)](#5-how-our-prediction-formula-works-no-math-phd-required)
6. [How Well Did the Model Perform in Historical "Blind Tests"?](#6-how-well-did-the-model-perform-in-historical-blind-tests)
7. [IPL 2027 Orange Cap Predictions & Breakdown](#7-ipl-2027-orange-cap-predictions--breakdown)
8. [The Machine Learning Nuances — Explained for Everyone](#8-the-machine-learning-nuances--explained-for-everyone)
9. [The Computer Science & Data Engineering Nuances — Explained Simply](#9-the-computer-science--data-engineering-nuances--explained-simply)
10. [Honest Limitations & What Could Beat Our Prediction](#10-honest-limitations--what-could-beat-our-prediction)
11. [Plain-English Glossary](#11-plain-english-glossary)

---

## 1. Executive Summary — The Short Answer

If you only read one minute of this report, read this:

- **Top Predicted Orange Cap Winner for IPL 2027:** **B Sai Sudharsan (Gujarat Titans)** — **547.4 predicted runs**
- **Close Co-Favourites (a razor-thin top tier):**
  - **#2 Virat Kohli (Royal Challengers Bengaluru)** — **538.7 runs** *(just 8.7 runs behind!)*
  - **#3 Shubman Gill (Gujarat Titans)** — **511.6 runs** *(35.8 runs behind #1)*
- **Why it's NOT a lock:** In historical blind tests across 2022–2026, an individual batter's actual season total lands within about **±98 runs** on average (and typical wider swings of **±134 runs**). Because only **8.7 runs** separate Sudharsan and Kohli, they are essentially in a **photo finish** entering IPL 2027.
- **Most fascinating surprise:** **Vaibhav Suryavanshi (Rajasthan Royals)** won the **2026 Orange Cap** with **776 runs** at a mind-blowing **237.3 strike rate** and **72 sixes** — yet our model ranks him **#5 (478.5 runs)** for 2027. Why? Because the model values *multi-season repeatability* over one explosive season, and historically, batters who score **88% of their runs from boundaries** see some natural cooling off the next year (more on this in Section 8!).
- **How reliable is our model?** On blind chronological tests across 2022–2026:
  - **Explains ~50% (`R² = 0.496`)** of the variation in how many runs every player scores the following year — using *only* pre-season stats.
  - Gets **5 out of the actual Top 10** run-scorers right on average every season (vs only **3.4/10** if you just guessed based on last year's runs).
  - In our **2026 blind test** (using only ≤2025 data), our model's **#1, #2, and #3 picks finished #4, #2, and #3 in real life** (Kohli, Gill, and Sudharsan)!

![IPL 2027 Top 10 Predictions](outputs/charts/09_ipl_2027_top10_predictions.png)

---

## 2. What We Discovered About 19 Years of IPL Cricket (2008–2026)

### A. The Game Got Dramatically Higher-Scoring
Before predicting anyone's future runs, we checked whether IPL cricket today is even the same game it was in 2008–2022. **It isn't.**

| Era | Avg Total Runs / Match (Both Teams) | Avg Runs / Team Innings | League Strike Rate | Boundary Run Share | Sixes / Match | Dot Ball % |
|---|---:|---:|---:|---:|---:|---:|
| **2008–2022** (15 seasons) | **311.7** | 155.8 | **128.5** | 59.0% | 11.4 | 38.2% |
| **2023–2026** (4 seasons) | **360.5** | 180.3 | **150.3** | 66.0% | 17.4 | 34.6% |
| **Change** | **+48.8 runs (+15.7%)** | **+24.4 runs** | **+21.8 SR** | **+7.0%** | **+6.0 sixes/match** | **−3.6%** |

And 2026 was the **highest-scoring season in IPL history**:
- **370.9 runs per match** (compare that to **286.3** in 2009!)
- **156.3 league strike rate** (up from **116.6** in 2009!)
- **19.3 sixes per match** (more than **double** 2009's 8.9 and 2011's 8.8!)
- **68.4%** of all bat runs now come from 4s and 6s!

**Why this matters:** A player scoring 550 runs in 2009 was having a legendary season; in 2026, 550 runs barely cracks the Top 10! That's why our ML model includes the **league's scoring environment** (`env_avg_runs_match`) from the prior year.

![Era Scoring Evolution](outputs/charts/02_era_scoring_evolution.png)

### B. All-Time IPL Run-Scoring Giants (2008–2026)

| Rank | Player | Seasons | Innings | Total Runs | Runs / Inn | Strike Rate | 50s | 100s | Orange Caps |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **V Kohli** | 19 | 275 | **9,336** | 33.9 | 134.8 | 68 | 9 | 2 |
| 2 | RG Sharma | 19 | 275 | 7,329 | 26.7 | 132.9 | 49 | 2 | 0 |
| 3 | S Dhawan | 17 | 221 | 6,769 | 30.6 | 127.1 | 51 | 2 | 0 |
| 4 | DA Warner | 15 | 184 | 6,565 | 35.7 | 139.8 | 62 | 4 | **3** |
| 5 | KL Rahul | 13 | 149 | 5,815 | **39.0** | 139.1 | 45 | 6 | 1 |
| 6 | SK Raina | 13 | 200 | 5,528 | 27.6 | 136.7 | 39 | 1 | 0 |
| 7 | MS Dhoni | 18 | 241 | 5,439 | 22.6 | 137.5 | 24 | 0 | 0 |
| 8 | AM Rahane | 18 | 197 | 5,367 | 27.2 | 125.6 | 35 | 2 | 0 |
| 9 | SV Samson | 14 | 185 | 5,181 | 28.0 | 141.1 | 27 | 5 | 0 |
| 10 | AB de Villiers | 14 | 170 | 5,162 | 30.4 | **151.7** | 40 | 3 | 0 |

*(Note: Super-over runs are excluded everywhere to match official IPL Orange Cap rules. Remember: `V Kohli`'s 2,007-run gap over #2 `RG Sharma` is one of the largest records in franchise T20 history.)*

---

## 3. Who Actually Wins the Orange Cap? (Patterns & Surprises)

We extracted all **19 Orange Cap winners** directly from ball-by-ball records (2008–2026):

| Season | Winner | Team | Inn | Runs | R/Inn | SR | 4s | 6s | 50+ Scores | HS | Win Margin |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2008 | SE Marsh | PBKS | 11 | 616 | 56.0 | 139.7 | 59 | 26 | 6 | 115 | +82 |
| 2009 | ML Hayden | CSK | 12 | 572 | 47.7 | 144.8 | 60 | 22 | 5 | 89 | +77 |
| 2010 | SR Tendulkar | MI | 15 | 618 | 41.2 | 132.6 | 86 | 3 | 5 | 89 | +46 |
| 2011 | CH Gayle | RCB | 12 | 608 | 50.7 | 183.1 | 56 | 44 | 5 | 107 | +51 |
| 2012 | CH Gayle | RCB | 14 | 733 | 52.4 | 160.7 | 46 | 59 | 8 | 128 | +143 |
| 2013 | MEK Hussey | CSK | 17 | 733 | 43.1 | 129.5 | 81 | 17 | 6 | 95 | +25 |
| 2014 | RV Uthappa | KKR | 16 | 660 | 41.3 | 137.8 | 74 | 18 | 5 | 83 | +94 |
| 2015 | DA Warner | SRH | 14 | 562 | 40.1 | 156.5 | 65 | 21 | 7 | 91 | +22 |
| 2016 | **V Kohli** | RCB | 16 | **973** | **60.8** | 152.0 | 83 | 38 | **11** | 113 | +125 |
| 2017 | DA Warner | SRH | 14 | 641 | 45.8 | 141.8 | 63 | 26 | 5 | 126 | +143 |
| 2018 | KS Williamson | SRH | 17 | 735 | 43.2 | 142.4 | 63 | 28 | 8 | 84 | +51 |
| 2019 | DA Warner | SRH | 12 | 692 | 57.7 | 143.9 | 57 | 21 | 9 | 100 | +99 |
| 2020 | KL Rahul | PBKS | 14 | 670 | 47.9 | 129.3 | 58 | 23 | 6 | 132 | +52 |
| 2021 | RD Gaikwad | CSK | 16 | 635 | 39.7 | 136.3 | 64 | 23 | 5 | 101 | **+2** |
| 2022 | JC Buttler | RR | 17 | 863 | 50.8 | 149.1 | 83 | 45 | 8 | 116 | **+247** |
| 2023 | Shubman Gill | GT | 17 | 890 | 52.4 | 157.8 | 85 | 33 | 7 | 129 | +160 |
| 2024 | V Kohli | RCB | 15 | 741 | 49.4 | 154.7 | 62 | 38 | 6 | 113 | +158 |
| 2025 | B Sai Sudharsan | GT | 15 | 759 | 50.6 | 156.2 | **88** | 21 | 7 | 108 | +42 |
| 2026 | V Suryavanshi | RR | 16 | 776 | 48.5 | **237.3** | 63 | **72** | 6 | 103 | +44 |

### The Big Myth-Busting Finding: What Separates #1 from #2–#10?

Many fans assume the Orange Cap winner just played more matches or hit one insane 150-run knock. **The data says otherwise:**

| Group | Avg Runs | Avg Innings | Avg Batting Position | Runs / Inn | Balls / Inn | Strike Rate | 50+ Scores | Share of Runs from Highest Score |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Orange Cap (#1)** | **709.3** | 14.7 | **1.53** (Opener) | **48.4** | **32.3** | **151.9** | **6.6** | **15.2%** (Lowest!) |
| **Contenders (#2–#10)** | 510.1 | **14.9** | 2.50 | 34.6 | 24.3 | 143.5 | 4.1 | 17.7% |
| **Other Regulars (#11+, ≥6 inn)** | 208.9 | 10.3 | 4.59 | 19.3 | 14.6 | 131.8 | 1.0 | **29.1%** (Highest!) |

1. **Innings played are basically identical** between #1 (`14.7`) and #2–#10 (`14.9`).
2. **Batting position is huge:** Almost every winner opens! On average, winners walk in at **#1.53** — meaning maximum balls available.
3. **Consistency beats fireworks:** Winners get only **15.2%** of their season's runs from their biggest single innings (versus **29.1%** for regular #11+ batters!). They simply pile up **6–7 fifties/hundreds** and occupy the crease for **~32 balls per innings**.

![Orange Cap Winning Runs](outputs/charts/01_orange_cap_winning_runs.png)
![Orange Cap vs Contenders](outputs/charts/03_orange_cap_vs_contenders.png)

---

## 4. Recent Form Landscape (2022–2026)

Over the last five IPL seasons (2022–2026), three distinct profiles stand out:

- **The Consistent Volume Machines:**
  - **Shubman Gill (GT):** 3,181 runs in 76 innings (41.9 R/inn, SR 152.6, trend **+25.8 runs/yr**)
  - **V Kohli (RCB):** 3,053 runs in 76 innings (40.2 R/inn, SR 146.0, trend **+68.6 runs/yr**)
  - **JC Buttler (GT):** 2,678 runs in 72 innings (37.2 R/inn, SR 149.5, trend **−52.8 runs/yr** — cooling from his historic 2022 peak of 863)
  - **KL Rahul (DC):** 2,542 runs in 64 innings (39.7 R/inn, SR 142.9, trend **+21.9 runs/yr**)
- **The Rocket-Ship Climber:**
  - **B Sai Sudharsan (GT):** 2,515 runs in just **57 innings** — **44.1 R/inn** (the **highest** among top scorers!) and a staggering **+155.1 runs/year** trend slope!
- **The Middle-Order Anomaly:**
  - **H Klaasen (SRH):** 2,038 runs in just 54 innings (37.7 R/inn, SR 169.1, trend **+53.6 runs/yr**) — virtually the only #4–#5 batter scoring at opener volume.
- **The Ultra-Aggressive Boundary Disruptors:**
  - **V Suryavanshi (RR):** 776 runs in 2026 alone (SR **237.3**, 72 sixes, **88.1%** boundary share — shattering Chris Gayle's single-season sixes record of 59!)
  - **Abhishek Sharma (SRH):** 2,138 runs in 5 years at **SR 175.8** and **75.8%** boundary share.

![Recent Form Trends 2022-2026](outputs/charts/05_recent_form_trends_2022_2026.png)

---

## 5. How Our Prediction Formula Works (No Math PhD Required)

Think of **Multiple Linear Regression** like a smart recipe that mixes **7 ingredients** (all measured *before* the season starts) to estimate a player's upcoming seasonal run total:

```text
Predicted Runs = 61.45
               + (  2.9225 × Last Season Runs per Innings )
               + (  2.8937 × Last Season Innings Batted   )
               + (  0.2098 × Last Season Strike Rate      )
               − ( 16.1897 × Last Season Batting Position )
               + (  0.3947 × 3-Year Average Seasonal Runs )
               − (  1.0499 × Last Season Boundary %       )
               + (  0.2730 × League Avg Runs per Match    )
```

### What Each Ingredient Means in Plain English

| Ingredient | Weight (`b`) | Relative Impact* | Plain-English Meaning |
|---|---:|---:|---|
| **3-Year Avg Runs** | `+0.3947` | **+58.7** (#1!) | Has this batter *repeatedly* scored big across multiple seasons? Rewards proven track records over one-hit wonders. |
| **Batting Position** | `−16.1897` | **−41.0** (#2!) | Every slot lower in the batting order costs **~16.2 predicted runs**. Opening (#1) vs batting #5 costs **~65 runs** simply due to fewer balls left! |
| **Runs per Innings** | `+2.9225` | **+32.1** (#3!) | How many runs did the player typically produce each time they walked out to bat last year? (Our honest substitute for official batting average.) |
| **Boundary %** | `−1.0499` | **−17.1** (#4!) | *Wait — why negative?!* When two players score at the **same speed and batting position**, the one relying heavily on risky 4s/6s tends to drop off slightly more next season than the one rotating strike calmly with 1s and 2s! |
| **Innings Batted** | `+2.8937` | **+12.2** (#5) | Playing more games last year signals fitness, franchise trust, and a secure spot in the XI. |
| **Strike Rate** | `+0.2098` | **+6.7** (#6) | Scoring faster squeezes a few extra runs out of the same number of balls faced. |
| **League Avg Runs/Match** | `+0.2730` | **+5.9** (#7) | Adjusts predictions upward during modern high-scoring IPL eras (like 2023–2026) and downward in lower-scoring eras. |

*\*Relative Impact ("Standardized Beta") tells you how many runs a prediction shifts when a single stat moves up by one typical "step" (1 standard deviation) across IPL batters — putting runs, percentages, and batting positions on a fair apples-to-apples scale.*

---

## 6. How Well Did the Model Perform in Historical "Blind Tests"?

We tested the model fairly by playing **"no time machine"**: to predict 2022, it could only see 2008–2021; to predict 2023, only 2008–2022; and so on up through 2026!

### A. Overall Accuracy (2022–2026 Walk-Forward Blind Tests)

| Model Tested | Features | Weighting | Avg Miss (MAE) | Big-Miss Score (RMSE) | Explained Variance (R²) | Top-10 Overlap | Ranking Score (Spearman ρ) |
|---|---:|---|---:|---:|---:|---:|---:|
| **Simple Baseline** (Last year's runs only) | 1 | Equal (2009+) | 107.6 runs | 143.7 runs | 0.420 (42.0%) | 3.4 / 10 | 0.709 |
| Compact Core | 5 | Equal (2009+) | 98.3 runs | 134.5 runs | 0.492 (49.2%) | 4.4 / 10 | 0.735 |
| **Selected Cricket MLR (Chosen)** | **7** | **Equal (2009+)** | **98.2 runs** | **134.0 runs** | **0.496 (49.6%)** | **5.0 / 10** | **0.741** |
| Selected + Momentum (`runs_trend`) | 8 | Equal (2009+) | 98.3 runs | 134.0 runs | 0.496 (49.6%) | 5.0 / 10 | 0.740 |
| "Kitchen Sink" (throw everything in) | 13 | Equal (2009+) | 98.8 runs | 133.1 runs | 0.503 (50.3%) | 4.8 / 10 | 0.747 |
| Selected MLR (recency decay `0.90`) | 7 | Newer heavier | 98.4 runs | 134.2 runs | 0.494 (49.4%) | 5.0 / 10 | 0.741 |
| Selected MLR (recency decay `0.80`) | 7 | Newer much heavier | 98.9 runs | 134.7 runs | 0.490 (49.0%) | 5.0 / 10 | 0.741 |
| Selected MLR (2016+ only) | 7 | Drop old seasons | 99.1 runs | 134.9 runs | 0.490 (49.0%) | 4.8 / 10 | 0.738 |

**Fixed Split Cross-Check** (Train 2009–2022 `n=1,106`, Test 2023–2026 `n=372`): **MAE = 97.8 runs, RMSE = 133.7 runs, R² = 0.514**.

### B. Season-by-Season Blind Test Results

| Test Season | Players Tested | Avg Miss (MAE) | RMSE | R² | Top-10 Overlap | Actual Orange Cap Winner | Where Our Model Ranked Them |
|---:|---:|---:|---:|---:|---:|---|---:|
| 2022 | 77 | 99.1 | 135.8 | 0.380 | 5 / 10 | JC Buttler (863) | #17 *(breakout year!)* |
| 2023 | 92 | 95.6 | 135.1 | 0.538 | **6 / 10** | Shubman Gill (890) | **#5** |
| 2024 | 93 | 104.5 | 138.5 | 0.360 | 3 / 10 | V Kohli (741) | **#4** |
| 2025 | 94 | 98.8 | 135.4 | 0.506 | **6 / 10** | B Sai Sudharsan (759) | **#10** |
| 2026 | 93 | **93.2** | **125.1** | **0.606** | 5 / 10 | V Suryavanshi (776) | #29 *(rookie breakout!)* |

**What does this tell a regular cricket fan?**
- When an **established star** wins the Orange Cap (Gill '23, Kohli '24, Sudharsan '25), our model consistently puts them inside the **Top 10 (and even Top 5!)** *before a single ball is bowled*.
- When a **sudden breakout** happens (Buttler jumping to 863 in 2022; teenage sensation Suryavanshi jumping from a short 2025 cameo to 776 in 2026), **no simple pre-season linear formula sees that spike coming**.
- In **2026**, our model's top three pre-season predictions were **#1 Kohli (actual #4, 675)**, **#2 Gill (actual #2, 732)**, and **#3 Sudharsan (actual #3, 722)** — extraordinary accuracy on the elite tier!

![Actual vs Predicted Runs](outputs/charts/07_actual_vs_predicted.png)
![Walk-Forward Validation & 2026 Backtest](outputs/charts/08_walkforward_top10_validation.png)

---

## 7. IPL 2027 Orange Cap Predictions & Breakdown

After applying verified post-auction squad & availability updates (as of Dec 27, 2026), **113 eligible batters** (played ≥3 innings in 2026) were ranked strictly by the trained formula:

| Rank | Player | 2027 Team | Predicted Runs | Realistic ±1 RMSE Band | 2026 Stats | 3Y Avg Runs | Why the Model Ranks Them Here |
|---:|---|---|---:|---:|---|---:|---|
| **1** | **B Sai Sudharsan** | GT | **547.4** | 413–681 | 722 runs, 17 inn, SR 158.0, pos 1.0, Bdy 66.5% | 669 | Best blend of #1 opener slot, 17-inn volume, +186 run 3Y pedigree, and low boundary-variance penalty. |
| **2** | **V Kohli** | RCB | **538.7** | 405–673 | 675 runs, 16 inn, SR 165.8, pos 2.0, Bdy 65.5% | **691** | **Highest 3Y avg in the league (+195 push!)** and safest opener balance (65.5% bdy). Only 8.7 behind #1! |
| **3** | **Shubman Gill** | GT | **511.6** | 378–646 | 732 runs, 16 inn, SR 163.0, pos 2.0, Bdy 67.5% | 603 | Highest 2026 R/Inn among the top three (+78 push); slightly behind on 3Y avg only because 2024 was quieter. |
| 4 | KL Rahul | DC | 479.5 | 346–613 | 593 runs, 14 inn, SR 174.4, pos 1.8, Bdy 69.1% | 551 | Ultra-reliable top-order output, improved modern SR (174.4), strong 3Y average. |
| 5 | V Suryavanshi | RR | 478.5 | 345–613 | **776 runs**, 16 inn, **SR 237.3**, pos 2.0, **Bdy 88.1%** | 514 | Biggest 2026 R/Inn (+86) & SR (+23) boost, offset by **−34 boundary-variance penalty** & shorter 2Y history. |
| 6 | Abhishek Sharma | SRH | 447.3 | 313–581 | 563 runs, 15 inn, SR 204.7, pos 1.3, Bdy 81.3% | 495 | Elite opening slot & blistering SR, tempered by high boundary reliance (−27 penalty). |
| 7 | H Klaasen | SRH | 437.8 | 304–572 | 624 runs, 15 inn, SR 160.0, **pos 4.3**, Bdy **60.6%** | 530 | **Only middle-order batter in Top 10.** Tiny boundary penalty (−4.8!) & huge 3Y consistency keep him right there. |
| 8 | P Simran Singh | PBKS | 435.4 | 301–569 | 510 runs, 13 inn, SR 168.9, pos 1.9, Bdy 70.2% | 481 | Steady opener trajectory across 3 seasons (slightly fewer innings in 2026 held him back). |
| 9 | SV Samson | CSK | 413.1 | 279–547 | 477 runs, 14 inn, SR 165.6, pos 1.0, Bdy 74.6% | 431 | Full-time opening role at CSK (+64 position boost), slightly lower 3Y consistency. |
| 10 | YBK Jaiswal | RR | 412.1 | 278–546 | 427 runs, 16 inn, SR 152.5, pos 1.0, Bdy 74.0% | 474 | Top-order lock + strong 3Y average keep him in the Top 10 despite a quieter 2026. |

**Verified Exclusions (Out of IPL 2027):**
- **Mitchell Marsh** (unfiltered prediction: 426.2) — withdrew from IPL 2027 to sign with PSL.
- **Travis Head** (unfiltered prediction: 390.0) — released / opted out of IPL 2027 to manage international workload.
- **Ajinkya Rahane** (unfiltered prediction: 342.7) — retired from IPL ahead of 2027.

*Notable Near-Misses (#11–#16):* C Connolly (`411.1`), RD Rickelton (`406.6`), Ishan Kishan (`405.7`), SS Iyer (`404.5`), Priyansh Arya (`402.0`), JC Buttler (`399.2`).

### Reading the Factor Contributions Chart
Every player starts from the **historical average eligible batter (`197.8 runs`)** — then each coloured bar adds or subtracts runs based on how far that player sits above or below average. Notice the brown bar going **left** (negative) for extreme boundary-hitters (`V Suryavanshi`, `Abhishek Sharma`) while the purple bar (`3Y Avg Runs`) drives **nearly half** of the advantage for `B Sai Sudharsan` and `V Kohli`!

![IPL 2027 Factor Contributions](outputs/charts/10_ipl_2027_factor_contributions.png)

---

## 8. The Machine Learning Nuances — Explained for Everyone

Here are the subtle statistical decisions that separate a *rigorous* ML project from a naive tutorial script:

### 1. Preventing "Data Leakage" (Never Peeking at the Exam Key)
- **What people get wrong:** Using a player's *2026* batting strike rate or *2026* innings count to predict their *2026* runs. Of course that gets 95% accuracy — you already cheated by seeing how often they batted in 2026!
- **What we did:** Every prediction for season `T` only touches data from seasons `<= T−1`. Even subtler: we did **not** remove injured players who only played 2 games in the test season (`T`)! Why? Because before the season starts, *you don't know who will get injured*. Keeping them inside our error metrics gives a brutally honest picture of real-world forecasting.

### 2. Chronological Walk-Forward Validation (Respecting the Arrow of Time)
- **What people get wrong:** Randomly shuffling all 2009–2026 rows into 80% train / 20% test. That lets the model learn from *2025* scoring trends to "predict" *2014*!
- **What we did:** We used **expanding-window walk-forward validation**: train on `2009–2021` → test `2022`; train on `2009–2022` → test `2023`; ... up to `2026`. That mimics real life, where you only ever know the past.

### 3. Why We Tested (and Rejected!) Recency Weighting
- **Intuition says:** "Surely recent years like 2023–2026 matter more than 2010 — let's give older seasons lower weights!"
- **Data said:** We tested exponential decay (`0.90`, `0.80`) *and* dropping seasons before 2016. **All three performed slightly worse** (`MAE 98.4–99.1` vs `98.2`, `R² 0.490–0.494` vs `0.496`).
- **Why?** Because throwing away (or shrinking) older data gives the model *fewer examples* to learn from, making the weights noisier. Meanwhile, including `env_avg_runs_match` already adjusts for the modern high-scoring era without sacrificing sample size (`n = 1,478`)! **Golden ML rule: test your intuition, don't assume it.**

### 4. Parsimony & Occam's Razor (Why 7 Features Beat 13)
- Throwing 13 overlapping stats into a model ("kitchen sink") made **average error worse** (`MAE 98.8` vs `98.2`) and **Top-10 overlap worse** (`4.8/10` vs `5.0/10`), even though raw `R²` ticked up from `0.496` to `0.503`. That's classic mild **overfitting**: extra redundant features memorize noise in the past instead of generalizing to the future.

### 5. Multicollinearity & VIF (Avoiding "Double-Counting Witnesses")
- Imagine asking **two identical twins** what happened and thinking you heard two independent witnesses. In stats, `prev_runs`, `recent_avg_runs_2y`, and `recent_avg_runs_3y` have correlations of `0.89–0.97`! Including all of them together causes coefficients to wobble wildly.
- We measured **VIF (Variance Inflation Factor)** — a score telling you how much one feature can already be predicted from the others (`1` = totally independent, `>10` = serious trouble). Every feature in our final 7-feature model sits comfortably between **1.12 and 5.16**.

![Feature Correlations](outputs/charts/06_feature_correlations.png)

### 6. The "Boundary %" Paradox (Statistical Suppression — Correlation ≠ Causation!)
- **Looking alone:** Higher `prev_boundary_pct` has a **positive** correlation (`r = +0.253`) with next-season runs — simply because good batters hit more boundaries than tailenders!
- **Holding other stats fixed inside MLR:** Its coefficient flips **negative (`−1.050`)**!
- **Plain-English explanation:** Picture two openers who both scored **45 runs/innings at a strike rate of 160**. Batter A did it with balanced rotation of strike (**60% boundaries**). Batter B did it by swinging for the fences (**88% boundaries**). Which approach repeats more reliably next season across different pitches and matchups? **Batter A.** The negative sign doesn't mean "hitting fours is bad" — it means *excess reliance on boundaries over strike rotation* signals higher variance and stronger regression to the mean!

### 7. Regression to the Mean & Why Linear Models Shrink Outliers
- Notice **B Sai Sudharsan** is predicted **547.4** even though he scored **722** in 2026 and **759** in 2025! Why does the model predict *less* than 700 for every top player?
- **Think of batting like coin flips + skill:** To win the Orange Cap with 750+ runs, a player needs **elite skill AND great luck** (staying healthy all 16 games, dropped catches, flat pitches, winning tosses, deep playoff run). Next year, their **skill** carries over — their **extraordinary luck** usually resets closer to average. Statistically, the single best *average* guess (minimizing squared error) pulls extreme highs slightly down and extreme lows slightly up. That's why we show the **±134 RMSE band (`413–681`)** — the actual winner *can* certainly hit 700+ again!

### 8. Choosing the Right Evaluation Metrics (MAE, MSE, RMSE, R², Top-10 Overlap, Spearman ρ)
- **MAE (98.2 runs):** Plain average miss — *"typically off by ~98 runs."*
- **RMSE (134.0 runs):** Like MAE, but punishes *huge* misses extra hard (because errors are squared first). The gap between `134` and `98` tells us big unexpected injuries/breakouts happen.
- **R² (0.496):** How much of next year's run-total differences we explain compared to just guessing the league average (~198 runs) for everyone. In noisy human sports like T20 cricket, ~50% out-of-sample variance explained from *pre-season stats alone* is genuinely strong!
- **Top-10 Overlap (5.0/10) & Spearman ρ (0.741):** Because our end goal is **ranking** Orange Cap contenders (not just predicting the #45 batter accurately), these ranking metrics verify the model actually puts the right stars near the top.

---

## 9. The Computer Science & Data Engineering Nuances — Explained Simply

Behind the statistics sits clean, defensive software engineering:

### 1. Audit First, Code Second (Defensive Schema Inspection)
Before writing a single line of modeling code, `01_inspect_data.py` checked shapes, data types, missing values, primary-key uniqueness, foreign-key matching between `matches.csv` and `deliveries.csv`, and column names. That caught **two critical surprises immediately**:
- The run column is named `batsman_run` (singular), not `batsman_runs` or `batter_runs`.
- **Wicket/dismissal columns do not exist at all** in `deliveries.csv`. Instead of guessing or downloading sketchy data silently, we explicitly documented the gap and built honest ball-by-ball substitutes (`runs_per_inn`, `avg_balls_per_inn`).

### 2. Domain-Exact Data Cleaning Rules
Raw logs can easily lie if you sum blindly. Our shared module (`src/cricket_utils.py`) encodes official cricket scoring rules:
- **Super overs excluded:** Filtered out `175` deliveries (`is_super_over == True` or `innings > 2`), matching official Orange Cap rules.
- **Balls faced rule:** Wides (`wide_runs > 0`) do **not** count as balls faced by the batter; no-balls **do** count! (Verified `0` cases of `batsman_run > 0` on a wide.)
- **Overthrow boundary rule:** Separated `29` deliveries where batters scored 4 or 6 via overthrows/running (`non_boundary == True`) from genuine boundary 4s and 6s.

### 3. Entity Resolution (Canonicalizing Historical Franchise Names)
Franchises rebranded over 19 years (`Delhi Daredevils → Delhi Capitals`, `Kings XI Punjab → Punjab Kings`, `Royal Challengers Bangalore → Royal Challengers Bengaluru`, `Rising Pune Supergiants → Rising Pune Supergiant`, `Deccan Chargers → Sunrisers Hyderabad`). Mapping them in one central dictionary (`TEAM_NAME_MAP`) stops the dataset from artificially splitting a single franchise into two separate teams.

### 4. Reconstructing Batting Entry Position from Raw Event Streams
`deliveries.csv` never gives a `batting_position` column! So we engineered an algorithm directly from the chronological ball-by-ball event stream:
1. Sort every delivery by `(match_id, innings, over_no, ball_no)`.
2. Assign a sequential counter (`seq = 0, 1, 2, ...`) inside each innings.
3. Take the **first appearance** of each player as striker (`batter`) **and** as `non_striker` (`outer join` + `min` — crucial so a non-striker opener who watches balls isn't mistakenly placed at #3!).
4. Break the exact `seq = 0` tie between the two openers deterministically (`striker → #1`, `non_striker → #2`), then assign cumulative ranks `1..11`.
This single reconstructed feature turned out to be the **#2 most influential driver in the entire model**!

### 5. Modular, Deterministic Pipeline Architecture
- **Single Source of Truth:** Shared logic lives in `src/config.py` and `src/cricket_utils.py` so EDA, validation, and 2027 prediction can never drift apart on definitions.
- **Orchestration:** `run_all.py` runs `01_inspect_data.py → 02_eda_analysis.py → 03_train_validate.py → 04_predict_2027.py` via `subprocess`, failing fast if any stage errors and reporting per-stage runtime.
- **100% Deterministic:** Ordinary Least Squares (`LinearRegression`) has an exact closed-form mathematical solution (no random seeds to fluctuate across runs), and `.venv` pins all library versions cleanly.
- **Environment Robustness:** Sets `MPLCONFIGDIR` to a local writable `.mplconfig` folder so chart rendering never fails on restricted user-home permissions.
- **Dynamic Report Generation:** `REPORT.md` is generated programmatically straight from computed DataFrames so numbers in prose never go stale relative to CSVs.

---

## 10. Honest Limitations & What Could Beat Our Prediction

1. **No Dismissal Data:** Official batting average, not-outs, and dismissal frequency are missing from `deliveries.csv` and could sharpen predictions slightly if added later.
2. **Injuries & Availability:** The model assumes every eligible player stays fit for a full 2027 season. A single hamstring strain or skipped series can knock 200+ runs off a prediction.
3. **Playoff Bonus Matches:** Teams reaching Qualifier 2 or the Final give their openers **16–17 innings** instead of **14** — worth roughly **+60–100 extra runs** right in the Orange Cap race!
4. **Batting-Order & Role Shifts:** Trades and auction buys (like `SV Samson` at CSK, `RR Pant` returning to DC, or `HH Pandya` moving to PBKS) can move players up or down the order.
5. **Unpredictable Breakout Stars:** As 2022 (`JC Buttler`) and 2026 (`V Suryavanshi`) proved, a youngster or reinvented star can smash linear expectations by 200–300 runs.
6. **Minimum History Filter:** Requiring `prev_innings >= 3` in 2026 excludes brand-new IPL 2027 debutants or players who missed all of 2026 through injury.

---

## 11. Plain-English Glossary

| Term | What It Actually Means |
|---|---|
| **Multiple Linear Regression (MLR)** | A transparent formula that adds up weighted clues (like last year's runs, batting position, and 3-year average) to estimate a number. |
| **Feature** | One measurable input clue fed into the model (e.g., `prev_bat_pos`). |
| **Target Variable** | The answer we want to predict (`Total Runs Scored in a Season`). |
| **Data Leakage** | Accidentally cheating by letting future information sneak into the clues used to predict that same season. |
| **Walk-Forward Validation** | Testing the model fairly across past years one by one, always pretending you don't know the future. |
| **MAE (Mean Absolute Error)** | The typical miss, in runs — e.g., `MAE = 98.2` means predictions are off by ~98 runs on average. |
| **RMSE (Root Mean Squared Error)** | Like MAE, except big misses count extra heavily (captures surprise injuries and explosions). |
| **R² (R-Squared)** | Fraction of the differences between players' real totals that our model successfully explains (`0%` = useless, `100%` = crystal ball; `49.6%` is strong for T20 cricket). |
| **Spearman ρ** | A score from `−1` to `+1` measuring whether the model gets the *ranking order* of players right (`0.741` is strong!). |
| **Multicollinearity / VIF** | When two input clues measure nearly the same thing, making the model's weights shaky. Low VIF (`<5–10`) means clean, distinct clues. |
| **Overfitting** | Memorizing past quirks instead of learning real patterns — hurts accuracy on new seasons. |
| **Regression to the Mean** | Extreme highs (or lows) naturally tend to drift somewhat back toward typical performance the next year. |
| **Suppression Effect** | When a clue looks positive alone (`boundary %`), yet flips negative once you hold speed and batting position equal because it reveals *risk/variance*. |

---

*Want to explore the underlying data or reproduce everything?*
- **Auto-generated summary:** [REPORT.md](REPORT.md)
- **All CSV outputs:** `outputs/tables/`
- **All 10 charts:** `outputs/charts/`
- **Re-run everything:** `.\.venv\Scripts\python.exe run_all.py`
