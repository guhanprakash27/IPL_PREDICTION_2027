"""Stage 0: Inspect matches.csv and deliveries.csv before writing analysis code.

Checks:
- File shapes, columns, data types
- Missing values and duplicates
- Season coverage and match counts (league vs playoff vs super over / no result)
- Match ID alignment between matches and deliveries
- Innings numbering, extras/dismissal columns, batting position availability
- Player name consistency hints and sample rows
- Quick raw verification of top run-scorers per season (2008-2026)
"""

import pandas as pd
import numpy as np

from src.config import MATCHES_CSV, DELIVERIES_CSV, TABLES_DIR


def main():
    print("=" * 80)
    print("STAGE 0: DATASET INSPECTION & DATA QUALITY AUDIT")
    print("=" * 80)

    matches = pd.read_csv(MATCHES_CSV)
    deliveries = pd.read_csv(DELIVERIES_CSV)

    print(f"\n1. SHAPES")
    print(f"   matches.csv   : {matches.shape[0]:,} rows x {matches.shape[1]} columns")
    print(f"   deliveries.csv: {deliveries.shape[0]:,} rows x {deliveries.shape[1]} columns")

    print(f"\n2. MATCHES COLUMNS & DTYPES")
    for col in matches.columns:
        n_miss = matches[col].isna().sum()
        n_uniq = matches[col].nunique(dropna=True)
        print(f"   {col:20s} | {str(matches[col].dtype):10s} | missing={n_miss:4d} | unique={n_uniq}")

    print(f"\n3. DELIVERIES COLUMNS & DTYPES")
    for col in deliveries.columns:
        n_miss = deliveries[col].isna().sum()
        n_uniq = deliveries[col].nunique(dropna=True)
        print(f"   {col:24s} | {str(deliveries[col].dtype):10s} | missing={n_miss:7d} | unique={n_uniq}")

    print(f"\n4. SAMPLE ROWS - DELIVERIES (first 5)")
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.width", 220)
    print(deliveries.head(5).to_string(index=False))

    print(f"\n5. DUPLICATES & KEY ALIGNMENT")
    print(f"   Duplicate match_id in matches.csv : {matches['match_id'].duplicated().sum()}")
    print(f"   Duplicate full rows in matches    : {matches.duplicated().sum()}")
    print(f"   Duplicate full rows in deliveries : {deliveries.duplicated().sum()}")

    m_ids = set(matches["match_id"].unique())
    d_ids = set(deliveries["match_id"].unique())
    print(f"   Match IDs in matches only         : {len(m_ids - d_ids)} -> {sorted(list(m_ids - d_ids))[:10]}")
    print(f"   Match IDs in deliveries only      : {len(d_ids - m_ids)} -> {sorted(list(d_ids - m_ids))[:10]}")

    print(f"\n6. SEASON COVERAGE & MATCH COUNTS")
    season_summary = matches.groupby("season").agg(
        total_matches=("match_id", "count"),
        league_matches=("is_playoff", lambda s: (~s.astype(bool)).sum()),
        playoff_matches=("is_playoff", lambda s: s.astype(bool).sum()),
        no_result_matches=("winner", lambda s: s.isna().sum()),
        super_over_matches=("super_over", lambda s: s.astype(bool).sum()),
        teams=("team1", lambda s: len(set(s))),
        min_date=("match_date", "min"),
        max_date=("match_date", "max"),
    )
    print(season_summary.to_string())
    season_summary.to_csv(TABLES_DIR / "audit_season_coverage.csv")

    print(f"\n7. UNIQUE TEAM NAMES (team1 / team2)")
    teams = sorted(set(matches["team1"].dropna()).union(set(matches["team2"].dropna())))
    for t in teams:
        print(f"   - {t}")

    print(f"\n8. INNINGS / EXTRAS / WICKET VALUE CHECKS")
    if "inning" in deliveries.columns:
        print(f"   inning value counts:\n{deliveries['inning'].value_counts().sort_index().to_string()}")
    elif "innings" in deliveries.columns:
        print(f"   innings value counts:\n{deliveries['innings'].value_counts().sort_index().to_string()}")

    for col in ["is_super_over", "super_over", "is_wicket", "is_wide", "is_noball", "is_legal_ball", "extra_type", "extras_type", "dismissal_kind", "wicket_kind", "batting_position"]:
        if col in deliveries.columns:
            print(f"   {col} values: {deliveries[col].value_counts(dropna=False).head(15).to_dict()}")

    # Check matches where result_type is missing (abandoned / no result)
    print(f"\n9. RESULT TYPE COUNTS")
    print(matches["result_type"].value_counts(dropna=False).to_string())

    # Identify batter and runs columns dynamically
    batter_col = next((c for c in ["batter", "batsman", "striker"] if c in deliveries.columns), None)
    runs_col = next((c for c in ["batsman_run", "batter_runs", "batsman_runs", "runs_batter"] if c in deliveries.columns), None)
    print(f"\n10. DETECTED BATTER='{batter_col}', BATTER_RUNS='{runs_col}'")
    print(f"    Dismissal/wicket columns present: {[c for c in deliveries.columns if 'wick' in c.lower() or 'dismiss' in c.lower() or 'out' in c.lower()]}")
    print(f"    over_no range: {deliveries['over_no'].min()}..{deliveries['over_no'].max()} | ball_no range: {deliveries['ball_no'].min()}..{deliveries['ball_no'].max()}")
    print(f"    phase values : {deliveries['phase'].value_counts(dropna=False).to_dict()}")

    # Data rule checks for cricket accuracy
    reg = deliveries[(~deliveries["is_super_over"].astype(bool)) & (deliveries["innings"] <= 2)]
    print(f"    Super over rows excluded: {len(deliveries) - len(reg):,}")
    print(f"    Rows with batsman_run > 0 on wide: {((reg['wide_runs'] > 0) & (reg[runs_col] > 0)).sum()}")
    print(f"    non_boundary=True with batsman_run==4: {((reg['non_boundary']) & (reg[runs_col] == 4)).sum()}")
    print(f"    non_boundary=True with batsman_run==6: {((reg['non_boundary']) & (reg[runs_col] == 6)).sum()}")
    print(f"    is_boundary=True value counts of batsman_run: {reg.loc[reg['is_boundary'], runs_col].value_counts().sort_index().to_dict()}")
    print(f"    is_boundary=False & batsman_run in [4,6]: {((~reg['is_boundary']) & (reg[runs_col].isin([4, 6]))).sum()}")

    if batter_col and runs_col:
        df_reg = reg.merge(matches[["match_id", "season"]], on="match_id", how="left")

        print("\n11. RAW TOP RUN SCORER PER SEASON (excluding super overs)")
        top_scorers = (
            df_reg.groupby(["season", batter_col])[runs_col]
            .sum()
            .reset_index()
            .sort_values(["season", runs_col], ascending=[True, False])
            .groupby("season")
            .head(1)
        )
        print(top_scorers.to_string(index=False))

        # Check potential duplicate/variant player names
        all_batters = sorted(df_reg[batter_col].dropna().unique())
        print(f"\n12. TOTAL UNIQUE BATTERS: {len(all_batters)}")
        check_surnames = [
            "Kohli", "Rohit", "Warner", "Gayle", "Gill", "Suryavanshi", "Sooryavanshi",
            "Buttler", "Sudharsan", "Gaikwad", "Rahul", "Samson", "Jaiswal", "Kishan",
            "Varma", "Patidar", "Pooran", "Klaasen", "Marsh", "Head", "Iyer", "Pant",
            "Simran", "Abhishek", "Narine", "Salt", "Suryakumar", "SA Yadav", "SKY",
            "Rinku", "RK Singh", "Dube", "Brevis", "Stubbs", "Rickelton", "Arya", "Rizvi",
        ]
        print("   Checking selected player name variants:")
        for sn in check_surnames:
            hits = [b for b in all_batters if sn.lower() in b.lower()]
            if hits:
                print(f"   [{sn}]: {hits}")

        # Check duplicate player name candidates (same exact surname + first initial)
        print("\n   Recent 2022-2026 top 40 run scorers (exact names in file):")
        rec = df_reg[df_reg["season"] >= 2022]
        top40 = rec.groupby(batter_col)[runs_col].sum().sort_values(ascending=False).head(40)
        print(top40.to_string())

        # Check if same player has multiple spellings in 2025-2026 specifically
        print("\n   2026 top 25 run scorers:")
        s26 = df_reg[df_reg["season"] == 2026]
        print(s26.groupby(batter_col)[runs_col].sum().sort_values(ascending=False).head(25).to_string())

    print("\n13. MATCH DATE CHECK")
    print(f"   Unique match_stage values: {matches['match_stage'].value_counts(dropna=False).to_dict()}")


if __name__ == "__main__":
    main()
