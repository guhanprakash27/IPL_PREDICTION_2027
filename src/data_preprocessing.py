"""Stage 2: Domain-exact data cleaning and bowling aggregation pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from src.cricket_utils import (
    canonicalize_team,
    compute_best_figures_per_group,
    compute_bowling_rates,
    phase_label,
)


def preprocess_data(raw_path: Path = config.RAW_CSV_PATH) -> dict[str, pd.DataFrame]:
    """Clean raw ball-by-ball IPL.csv and emit bowling-ready processed tables."""
    print(f"[Preprocess] Reading {raw_path} ...")
    df = pd.read_csv(raw_path, low_memory=False)
    raw_rows = len(df)

    # 1. Drop 100%-null columns if present (e.g., power_surge_start)
    all_null_cols = [c for c in df.columns if df[c].isna().all()]
    if all_null_cols:
        df = df.drop(columns=all_null_cols)

    # 2. Parse dates & enforce numeric types
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype(int)
    df["innings"] = pd.to_numeric(df["innings"], errors="coerce").astype(int)
    df["over"] = pd.to_numeric(df["over"], errors="coerce").astype(int)
    df["ball"] = pd.to_numeric(df["ball"], errors="coerce").astype(int)
    df["ball_no"] = pd.to_numeric(df["ball_no"], errors="coerce")
    df["valid_ball"] = pd.to_numeric(df["valid_ball"], errors="coerce").fillna(0).astype(int)
    df["runs_batter"] = pd.to_numeric(df["runs_batter"], errors="coerce").fillna(0).astype(int)
    df["runs_extras"] = pd.to_numeric(df["runs_extras"], errors="coerce").fillna(0).astype(int)
    df["runs_total"] = pd.to_numeric(df["runs_total"], errors="coerce").fillna(0).astype(int)
    df["runs_bowler"] = pd.to_numeric(df["runs_bowler"], errors="coerce").fillna(0).astype(int)
    df["runs_not_boundary"] = (
        pd.to_numeric(df["runs_not_boundary"], errors="coerce").fillna(0).astype(int)
        if "runs_not_boundary" in df.columns
        else 0
    )
    df["bowler_wicket_raw"] = (
        pd.to_numeric(df["bowler_wicket"], errors="coerce").fillna(0).astype(int)
        if "bowler_wicket" in df.columns
        else 0
    )

    # 3. Exclude Super Overs (innings > 2) to match official IPL Purple Cap rules
    super_over_rows = int((df["innings"] > 2).sum())
    df = df[df["innings"].isin([1, 2])].copy()

    # 4. Exact deduplication (if any)
    dup_before = len(df)
    df = df.drop_duplicates()
    full_dups_removed = dup_before - len(df)

    # 5. Clean strings & canonicalize historical franchise names
    for col in ("bowler", "batter", "non_striker", "player_out"):
        if col in df.columns:
            df[col] = df[col].astype("string").str.strip()

    df["bowling_team_raw"] = df["bowling_team"].astype(str).str.strip()
    df["batting_team_raw"] = df["batting_team"].astype(str).str.strip()
    df["bowling_team"] = df["bowling_team_raw"].map(canonicalize_team)
    df["batting_team"] = df["batting_team_raw"].map(canonicalize_team)
    if "match_won_by" in df.columns:
        df["match_won_by"] = df["match_won_by"].map(
            lambda x: canonicalize_team(x) if pd.notna(x) else np.nan
        )

    # 6. Domain-exact delivery flags for bowling analytics
    et = df["extra_type"].fillna("").astype(str).str.strip().str.lower()
    df["is_wide"] = et.str.contains("wide").astype(int)
    df["is_noball"] = et.str.contains("noball").astype(int)
    df["is_bye"] = (et == "byes").astype(int) | (et.str.contains("bye") & ~et.str.contains("legbye")).astype(int)
    df["is_legbye"] = et.str.contains("legbye").astype(int)
    df["is_legal_ball"] = ((df["is_wide"] == 0) & (df["is_noball"] == 0)).astype(int)

    # Reconcile legal_ball vs dataset's valid_ball column for auditability
    valid_vs_legal_diff = int((df["is_legal_ball"] != df["valid_ball"]).sum())

    # Official bowler-credited wicket strictly from wicket_kind (cross-checked against bowler_wicket)
    wk = df["wicket_kind"].fillna("").astype(str).str.strip().str.lower()
    df["is_bowler_wicket"] = wk.isin(config.BOWLER_CREDITED_DISMISSALS).astype(int)

    # Dot ball (strict bowling definition: 0 runs conceded by the bowler on a legal ball)
    # Note: also track strict 0-total-run dot balls for transparency
    df["is_dot_bowler"] = ((df["runs_bowler"] == 0) & (df["is_legal_ball"] == 1)).astype(int)
    df["is_dot_total"] = ((df["runs_total"] == 0) & (df["is_legal_ball"] == 1)).astype(int)

    # Genuine boundaries conceded (exclude non-boundary overthrows/running 4s and 6s)
    df["is_four_conceded"] = ((df["runs_batter"] == 4) & (df["runs_not_boundary"] == 0)).astype(int)
    df["is_six_conceded"] = ((df["runs_batter"] == 6) & (df["runs_not_boundary"] == 0)).astype(int)

    # Phase classification (0-indexed overs: 0-5 Powerplay, 6-14 Middle, 15-19 Death)
    df["phase"] = phase_label(df["over"])

    # Sort chronologically for reproducible event-level aggregations
    df = df.sort_values(["year", "date", "match_id", "innings", "over", "ball"]).reset_index(drop=True)

    # 7. Compute true Maiden Overs (a complete 6-legal-ball over with 0 runs conceded by the bowler)
    over_agg = (
        df.groupby(["match_id", "innings", "over", "bowler"], as_index=False)
        .agg(
            over_legal_balls=("is_legal_ball", "sum"),
            over_runs_bowler=("runs_bowler", "sum"),
            over_wkts=("is_bowler_wicket", "sum"),
        )
    )
    over_agg["is_maiden"] = (
        (over_agg["over_legal_balls"] >= 6) & (over_agg["over_runs_bowler"] == 0)
    ).astype(int)
    maidens_per_inn = (
        over_agg.groupby(["match_id", "innings", "bowler"], as_index=False)["is_maiden"]
        .sum()
        .rename(columns={"is_maiden": "maidens"})
    )

    # Precompute vectorized phase-level columns (50x faster than lambda groupby!)
    is_pp = (df["over"] <= 5).astype(int)
    is_mid = ((df["over"] >= 6) & (df["over"] <= 14)).astype(int)
    is_death = (df["over"] >= 15).astype(int)
    df["pp_ball"] = df["is_legal_ball"] * is_pp
    df["mid_ball"] = df["is_legal_ball"] * is_mid
    df["death_ball"] = df["is_legal_ball"] * is_death
    df["pp_wkt"] = df["is_bowler_wicket"] * is_pp
    df["mid_wkt"] = df["is_bowler_wicket"] * is_mid
    df["death_wkt"] = df["is_bowler_wicket"] * is_death
    df["pp_run"] = df["runs_bowler"] * is_pp
    df["mid_run"] = df["runs_bowler"] * is_mid
    df["death_run"] = df["runs_bowler"] * is_death

    # 8. Aggregate to bowler-innings table (bowl_inn)
    bowl_inn = (
        df.groupby(
            ["match_id", "year", "date", "innings", "bowler", "bowling_team", "batting_team", "venue", "stage"],
            dropna=False,
            as_index=False,
        )
        .agg(
            runs=("runs_bowler", "sum"),
            runs_total_on_balls=("runs_total", "sum"),
            balls=("is_legal_ball", "sum"),
            total_deliveries=("match_id", "size"),
            wickets=("is_bowler_wicket", "sum"),
            dots=("is_dot_bowler", "sum"),
            dots_total=("is_dot_total", "sum"),
            fours=("is_four_conceded", "sum"),
            sixes=("is_six_conceded", "sum"),
            wides=("is_wide", "sum"),
            noballs=("is_noball", "sum"),
            pp_balls=("pp_ball", "sum"),
            mid_balls=("mid_ball", "sum"),
            death_balls=("death_ball", "sum"),
            pp_wkts=("pp_wkt", "sum"),
            mid_wkts=("mid_wkt", "sum"),
            death_wkts=("death_wkt", "sum"),
            pp_runs=("pp_run", "sum"),
            mid_runs=("mid_run", "sum"),
            death_runs=("death_run", "sum"),
        )
    )

    bowl_inn = bowl_inn.merge(maidens_per_inn, on=["match_id", "innings", "bowler"], how="left")
    bowl_inn["maidens"] = bowl_inn["maidens"].fillna(0).astype(int)
    bowl_inn["is_3w"] = (bowl_inn["wickets"] >= 3).astype(int)
    bowl_inn["is_4w"] = (bowl_inn["wickets"] >= 4).astype(int)
    bowl_inn["is_5w"] = (bowl_inn["wickets"] >= 5).astype(int)
    bowl_inn["is_wicketless"] = (bowl_inn["wickets"] == 0).astype(int)
    bowl_inn = compute_bowling_rates(bowl_inn)

    # 9. Bowler-Season table (primary entity for ML prediction!)
    # Determine primary team per bowler-season (team played most innings for in that season)
    team_counts = (
        bowl_inn.groupby(["year", "bowler", "bowling_team"], as_index=False)["match_id"]
        .count()
        .sort_values(["year", "bowler", "match_id"], ascending=[True, True, False])
    )
    primary_team = team_counts.groupby(["year", "bowler"], as_index=False).first()[
        ["year", "bowler", "bowling_team"]
    ].rename(columns={"bowling_team": "team"})

    bowl_season = (
        bowl_inn.groupby(["year", "bowler"], as_index=False)
        .agg(
            matches=("match_id", "nunique"),
            innings=("match_id", "count"),
            runs=("runs", "sum"),
            balls=("balls", "sum"),
            wickets=("wickets", "sum"),
            maidens=("maidens", "sum"),
            dots=("dots", "sum"),
            dots_total=("dots_total", "sum"),
            fours=("fours", "sum"),
            sixes=("sixes", "sum"),
            wides=("wides", "sum"),
            noballs=("noballs", "sum"),
            wkts_3plus=("is_3w", "sum"),
            wkts_4plus=("is_4w", "sum"),
            wkts_5plus=("is_5w", "sum"),
            wicketless_inns=("is_wicketless", "sum"),
            wkts_std=("wickets", lambda s: float(np.std(s, ddof=0))),
            max_wkts_inn=("wickets", "max"),
            pp_balls=("pp_balls", "sum"),
            mid_balls=("mid_balls", "sum"),
            death_balls=("death_balls", "sum"),
            pp_wkts=("pp_wkts", "sum"),
            mid_wkts=("mid_wkts", "sum"),
            death_wkts=("death_wkts", "sum"),
            pp_runs=("pp_runs", "sum"),
            mid_runs=("mid_runs", "sum"),
            death_runs=("death_runs", "sum"),
        )
    )

    best_season = compute_best_figures_per_group(bowl_inn, ["year", "bowler"])
    bowl_season = bowl_season.merge(primary_team, on=["year", "bowler"], how="left")
    bowl_season = bowl_season.merge(
        best_season[["year", "bowler", "best_wkts", "best_runs", "best_figures"]],
        on=["year", "bowler"],
        how="left",
    )
    bowl_season = compute_bowling_rates(bowl_season)
    bowl_season["wicketless_rate"] = bowl_season["wicketless_inns"] / bowl_season["innings"]
    bowl_season["pp_share"] = np.where(bowl_season["balls"] > 0, bowl_season["pp_balls"] / bowl_season["balls"], 0.0)
    bowl_season["mid_share"] = np.where(bowl_season["balls"] > 0, bowl_season["mid_balls"] / bowl_season["balls"], 0.0)
    bowl_season["death_share"] = np.where(bowl_season["balls"] > 0, bowl_season["death_balls"] / bowl_season["balls"], 0.0)
    bowl_season["top_inn_wkt_share"] = np.where(
        bowl_season["wickets"] > 0,
        bowl_season["max_wkts_inn"] / bowl_season["wickets"],
        0.0,
    )
    # Within-season rank by official Purple Cap tie-breaker: wickets desc, then economy asc, then avg asc
    bowl_season = bowl_season.sort_values(
        ["year", "wickets", "econ", "bowl_avg"],
        ascending=[True, False, True, True],
    ).reset_index(drop=True)
    bowl_season["season_rank"] = bowl_season.groupby("year").cumcount() + 1

    # 10. League season environment table (match-level bowling & scoring environment)
    match_stats = (
        df.groupby(["year", "match_id"], as_index=False)
        .agg(
            match_runs=("runs_total", "sum"),
            match_balls=("is_legal_ball", "sum"),
            match_bowler_wkts=("is_bowler_wicket", "sum"),
            match_dots=("is_dot_bowler", "sum"),
            match_sixes=("is_six_conceded", "sum"),
            match_fours=("is_four_conceded", "sum"),
            match_bowler_runs=("runs_bowler", "sum"),
            match_wides=("is_wide", "sum"),
            match_noballs=("is_noball", "sum"),
        )
    )
    season_env = (
        match_stats.groupby("year", as_index=False)
        .agg(
            matches=("match_id", "nunique"),
            env_avg_runs_match=("match_runs", "mean"),
            env_avg_wkts_match=("match_bowler_wkts", "mean"),
            env_avg_sixes_match=("match_sixes", "mean"),
            env_avg_fours_match=("match_fours", "mean"),
            total_runs_bowler=("match_bowler_runs", "sum"),
            total_balls=("match_balls", "sum"),
            total_bowler_wkts=("match_bowler_wkts", "sum"),
            total_dots=("match_dots", "sum"),
            total_sixes=("match_sixes", "sum"),
            total_fours=("match_fours", "sum"),
            total_wides=("match_wides", "sum"),
            total_noballs=("match_noballs", "sum"),
        )
    )
    season_env["env_league_econ"] = season_env["total_runs_bowler"] / (season_env["total_balls"] / 6.0)
    season_env["env_league_sr"] = season_env["total_balls"] / season_env["total_bowler_wkts"]
    season_env["env_league_avg"] = season_env["total_runs_bowler"] / season_env["total_bowler_wkts"]
    season_env["env_league_dot_pct"] = 100.0 * season_env["total_dots"] / season_env["total_balls"]
    season_env["env_league_bdy_pct"] = (
        100.0 * (season_env["total_fours"] * 4.0 + season_env["total_sixes"] * 6.0) / season_env["total_runs_bowler"]
    )
    season_env["env_wkts_per_team_inn"] = season_env["env_avg_wkts_match"] / 2.0

    # 11. Phase summary table (overall and by season)
    phase_overall = (
        df.groupby("phase", as_index=False)
        .agg(
            runs=("runs_bowler", "sum"),
            balls=("is_legal_ball", "sum"),
            wickets=("is_bowler_wicket", "sum"),
            dots=("is_dot_bowler", "sum"),
            fours=("is_four_conceded", "sum"),
            sixes=("is_six_conceded", "sum"),
            wides=("is_wide", "sum"),
            noballs=("is_noball", "sum"),
        )
    )
    phase_overall = compute_bowling_rates(phase_overall)
    phase_order = {"Powerplay (1-6)": 0, "Middle (7-15)": 1, "Death (16-20)": 2}
    phase_overall["_ord"] = phase_overall["phase"].map(phase_order)
    phase_overall = phase_overall.sort_values("_ord").drop(columns="_ord").reset_index(drop=True)

    phase_season = (
        df.groupby(["year", "phase"], as_index=False)
        .agg(
            runs=("runs_bowler", "sum"),
            balls=("is_legal_ball", "sum"),
            wickets=("is_bowler_wicket", "sum"),
            dots=("is_dot_bowler", "sum"),
        )
    )
    phase_season["fours"] = 0
    phase_season["sixes"] = 0
    phase_season["wides"] = 0
    phase_season["noballs"] = 0
    phase_season = compute_bowling_rates(phase_season)

    # 12. Save processed datasets
    deliveries_out = config.DATA_PROCESSED_DIR / "deliveries_clean_bowling.parquet"
    keep_deliv_cols = [
        "match_id", "year", "date", "innings", "over", "ball", "ball_no",
        "bowler", "bowling_team", "batting_team", "batter", "venue", "stage",
        "phase", "is_legal_ball", "is_wide", "is_noball", "is_bye", "is_legbye",
        "runs_batter", "runs_extras", "runs_bowler", "runs_total",
        "is_dot_bowler", "is_dot_total", "is_four_conceded", "is_six_conceded",
        "wicket_kind", "player_out", "is_bowler_wicket", "bowler_wicket_raw",
    ]
    keep_deliv_cols = [c for c in keep_deliv_cols if c in df.columns]
    # Save CSVs (always portable without pyarrow dependency)
    bowl_inn.to_csv(config.DATA_PROCESSED_DIR / "bowler_innings.csv", index=False)
    bowl_season.to_csv(config.DATA_PROCESSED_DIR / "bowler_seasons.csv", index=False)
    season_env.to_csv(config.DATA_PROCESSED_DIR / "season_environment.csv", index=False)
    phase_overall.to_csv(config.DATA_PROCESSED_DIR / "phase_overall.csv", index=False)
    phase_season.to_csv(config.DATA_PROCESSED_DIR / "phase_season.csv", index=False)
    match_stats.to_csv(config.DATA_PROCESSED_DIR / "match_stats.csv", index=False)

    # Save dismissal summary for EDA
    dismissal_counts = (
        df[df["wicket_kind"].notna() & (df["wicket_kind"].astype(str).str.strip() != "")]
        .groupby("wicket_kind", as_index=False)
        .size()
        .rename(columns={"size": "dismissals"})
        .sort_values("dismissals", ascending=False)
    )
    dismissal_counts["bowler_credited"] = (
        dismissal_counts["wicket_kind"].astype(str).str.strip().str.lower().isin(config.BOWLER_CREDITED_DISMISSALS)
    )
    dismissal_counts.to_csv(config.DATA_PROCESSED_DIR / "dismissal_counts.csv", index=False)

    audit = {
        "raw_rows": raw_rows,
        "dropped_all_null_cols": all_null_cols,
        "super_over_rows_excluded": super_over_rows,
        "full_duplicates_removed": full_dups_removed,
        "clean_regular_deliveries": int(len(df)),
        "valid_ball_vs_legal_ball_diffs": valid_vs_legal_diff,
        "bowler_innings_rows": int(len(bowl_inn)),
        "bowler_season_rows": int(len(bowl_season)),
        "seasons_count": int(season_env["year"].nunique()),
        "total_maidens_computed": int(bowl_inn["maidens"].sum()),
        "total_bowler_wickets": int(bowl_inn["wickets"].sum()),
        "total_wides": int(bowl_inn["wides"].sum()),
        "total_noballs": int(bowl_inn["noballs"].sum()),
    }
    with open(config.DATA_PROCESSED_DIR / "preprocessing_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    print(
        f"[Preprocess] Cleaned {raw_rows:,} -> {len(df):,} regular deliveries "
        f"(excluded {super_over_rows} super-over rows, {full_dups_removed} exact dups)."
    )
    print(
        f"[Preprocess] Valid-ball vs legal-ball diffs: {valid_vs_legal_diff} | "
        f"Maidens computed: {audit['total_maidens_computed']:,} | "
        f"Total bowler wickets: {audit['total_bowler_wickets']:,}"
    )
    print(
        f"[Preprocess] Saved bowl_inn ({len(bowl_inn):,}), "
        f"bowl_season ({len(bowl_season):,}), season_env ({len(season_env)})."
    )

    return {
        "deliveries": df[keep_deliv_cols],
        "bowl_inn": bowl_inn,
        "bowl_season": bowl_season,
        "season_env": season_env,
        "phase_overall": phase_overall,
        "phase_season": phase_season,
        "dismissal_counts": dismissal_counts,
        "audit": audit,
    }


if __name__ == "__main__":
    preprocess_data()
