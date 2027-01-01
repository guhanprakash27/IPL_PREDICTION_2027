"""Shared cricket analytics utilities built on verified matches.csv and deliveries.csv schemas.

Important data-audit findings handled here:
1. deliveries.csv contains `batsman_run` (singular), `is_super_over`, `wide_runs`, `noball_runs`,
   `is_boundary`, `non_boundary`, `phase` (powerplay/middle/death), `over_no` (0-19), `ball_no`.
2. deliveries.csv does NOT contain wicket/dismissal columns (`player_dismissed`, `dismissal_kind`,
   `is_wicket`). Therefore official Batting Average, Not-Outs, and Dismissal Frequency CANNOT be
   computed from these files and are never fabricated. Instead we compute exact Runs per Innings
   and Average Balls Faced per Innings as transparent, cricket-meaningful substitutes.
3. Super over deliveries (`is_super_over == True` or `innings > 2`) are excluded from seasonal
   run totals to match official IPL Orange Cap accounting.
4. Franchise rebrands are normalized via TEAM_NAME_MAP so historical trends remain consistent.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import MATCHES_CSV, DELIVERIES_CSV, TEAM_NAME_MAP


def load_clean_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load matches and deliveries, normalize team names, and exclude super overs."""
    matches = pd.read_csv(MATCHES_CSV)
    deliveries = pd.read_csv(DELIVERIES_CSV)

    matches["match_date"] = pd.to_datetime(matches["match_date"])
    for col in ("team1", "team2", "toss_winner", "winner"):
        matches[col] = matches[col].replace(TEAM_NAME_MAP)

    deliveries["batting_team"] = deliveries["batting_team"].replace(TEAM_NAME_MAP)
    deliveries["bowling_team"] = deliveries["bowling_team"].replace(TEAM_NAME_MAP)

    # Exclude super overs (official Orange Cap counts regular innings 1 and 2 only)
    reg = deliveries[
        (~deliveries["is_super_over"].astype(bool)) & (deliveries["innings"] <= 2)
    ].copy()

    # Attach season and match metadata
    reg = reg.merge(
        matches[["match_id", "season", "match_date", "match_stage", "is_playoff"]],
        on="match_id",
        how="left",
    )

    # Cricket rule: wides do NOT count as balls faced; no-balls DO count as balls faced
    reg["is_ball_faced"] = (reg["wide_runs"] == 0).astype(int)
    reg["is_four"] = ((reg["batsman_run"] == 4) & (~reg["non_boundary"].astype(bool))).astype(int)
    reg["is_six"] = ((reg["batsman_run"] == 6) & (~reg["non_boundary"].astype(bool))).astype(int)
    reg["is_batter_dot"] = ((reg["batsman_run"] == 0) & (reg["wide_runs"] == 0)).astype(int)
    reg["pp_runs"] = np.where(reg["phase"] == "powerplay", reg["batsman_run"], 0)
    reg["mid_runs"] = np.where(reg["phase"] == "middle", reg["batsman_run"], 0)
    reg["death_runs"] = np.where(reg["phase"] == "death", reg["batsman_run"], 0)

    return matches, reg


def compute_batting_entry_positions(reg: pd.DataFrame) -> pd.DataFrame:
    """Compute exact batting entry position (1-11) for each batter in each match-innings.

    Uses the chronological order of first appearance as either striker (`batter`) or
    `non_striker`. Openers on the first ball of the innings receive positions 1 and 2.
    """
    ordered = reg.sort_values(["match_id", "innings", "over_no", "ball_no"]).copy()
    ordered["seq"] = ordered.groupby(["match_id", "innings"]).cumcount()

    striker_first = (
        ordered.groupby(["match_id", "innings", "batter"], as_index=False)["seq"]
        .min()
        .rename(columns={"batter": "player", "seq": "first_seq_s"})
    )
    non_striker_first = (
        ordered.groupby(["match_id", "innings", "non_striker"], as_index=False)["seq"]
        .min()
        .rename(columns={"non_striker": "player", "seq": "first_seq_ns"})
    )

    # First appearance as either batter or non-striker
    apps = striker_first.merge(
        non_striker_first, on=["match_id", "innings", "player"], how="outer"
    )
    apps["first_seq"] = apps[["first_seq_s", "first_seq_ns"]].min(axis=1)
    # Break exact ties (opening pair at seq=0) by putting striker at #1 and non-striker at #2
    apps["tie_break"] = np.where(apps["first_seq_s"] == apps["first_seq"], 0, 1)
    apps = apps.sort_values(["match_id", "innings", "first_seq", "tie_break"])
    apps["batting_position"] = apps.groupby(["match_id", "innings"]).cumcount() + 1

    return apps[["match_id", "innings", "player", "batting_position"]].rename(
        columns={"player": "batter"}
    )


def compute_innings_stats(reg: pd.DataFrame) -> pd.DataFrame:
    """Aggregate ball-by-ball records to one row per batter per match-innings."""
    inn = (
        reg.groupby(["season", "match_id", "innings", "batting_team", "batter"], as_index=False)
        .agg(
            runs=("batsman_run", "sum"),
            balls_faced=("is_ball_faced", "sum"),
            fours=("is_four", "sum"),
            sixes=("is_six", "sum"),
            dots=("is_batter_dot", "sum"),
            pp_runs=("pp_runs", "sum"),
            mid_runs=("mid_runs", "sum"),
            death_runs=("death_runs", "sum"),
        )
    )

    pos = compute_batting_entry_positions(reg)
    inn = inn.merge(pos, on=["match_id", "innings", "batter"], how="left")

    inn["boundary_runs"] = 4 * inn["fours"] + 6 * inn["sixes"]
    inn["is_30plus"] = (inn["runs"] >= 30).astype(int)
    inn["is_50"] = ((inn["runs"] >= 50) & (inn["runs"] < 100)).astype(int)
    inn["is_100"] = (inn["runs"] >= 100).astype(int)
    inn["is_50plus"] = (inn["runs"] >= 50).astype(int)
    return inn


def compute_team_matches_per_season(matches: pd.DataFrame) -> pd.DataFrame:
    """Count total matches played by each franchise in each season (denominator for availability)."""
    t1 = matches[["season", "match_id", "team1"]].rename(columns={"team1": "team"})
    t2 = matches[["season", "match_id", "team2"]].rename(columns={"team2": "team"})
    both = pd.concat([t1, t2], ignore_index=True).drop_duplicates()
    return (
        both.groupby(["season", "team"], as_index=False)["match_id"]
        .count()
        .rename(columns={"match_id": "team_matches"})
    )


def compute_player_season_stats(matches: pd.DataFrame, reg: pd.DataFrame) -> pd.DataFrame:
    """Aggregate innings stats to exact player-season batting profiles."""
    inn = compute_innings_stats(reg)
    team_matches = compute_team_matches_per_season(matches)

    # Primary franchise played for in that season (most innings batted)
    primary_team = (
        inn.groupby(["season", "batter", "batting_team"], as_index=False)["match_id"]
        .count()
        .sort_values(["season", "batter", "match_id"], ascending=[True, True, False])
        .groupby(["season", "batter"], as_index=False)
        .first()[["season", "batter", "batting_team"]]
        .rename(columns={"batting_team": "team"})
    )

    ps = (
        inn.groupby(["season", "batter"], as_index=False)
        .agg(
            innings=("match_id", "nunique"),
            runs=("runs", "sum"),
            balls_faced=("balls_faced", "sum"),
            fours=("fours", "sum"),
            sixes=("sixes", "sum"),
            dots=("dots", "sum"),
            boundary_runs=("boundary_runs", "sum"),
            pp_runs=("pp_runs", "sum"),
            mid_runs=("mid_runs", "sum"),
            death_runs=("death_runs", "sum"),
            thirties_plus=("is_30plus", "sum"),
            fifties=("is_50", "sum"),
            hundreds=("is_100", "sum"),
            fifty_plus=("is_50plus", "sum"),
            highest_score=("runs", "max"),
            runs_std=("runs", "std"),
            avg_bat_pos=("batting_position", "mean"),
        )
    )
    ps["runs_std"] = ps["runs_std"].fillna(0.0)
    ps = ps.merge(primary_team, on=["season", "batter"], how="left")
    ps = ps.merge(team_matches, on=["season", "team"], how="left")

    # Derived cricket metrics (safe division)
    ps["runs_per_inn"] = ps["runs"] / ps["innings"].clip(lower=1)
    ps["avg_balls_per_inn"] = ps["balls_faced"] / ps["innings"].clip(lower=1)
    ps["strike_rate"] = np.where(
        ps["balls_faced"] > 0, (ps["runs"] / ps["balls_faced"]) * 100.0, 0.0
    )
    ps["boundary_pct"] = np.where(
        ps["runs"] > 0, (ps["boundary_runs"] / ps["runs"]) * 100.0, 0.0
    )
    ps["boundaries_per_ball"] = np.where(
        ps["balls_faced"] > 0, (ps["fours"] + ps["sixes"]) / ps["balls_faced"], 0.0
    )
    ps["dot_ball_pct"] = np.where(
        ps["balls_faced"] > 0, (ps["dots"] / ps["balls_faced"]) * 100.0, 0.0
    )
    ps["fifty_plus_rate"] = ps["fifty_plus"] / ps["innings"].clip(lower=1)
    ps["thirty_plus_rate"] = ps["thirties_plus"] / ps["innings"].clip(lower=1)
    ps["inn_share_of_team"] = ps["innings"] / ps["team_matches"].clip(lower=1)
    ps["pp_run_share"] = np.where(ps["runs"] > 0, ps["pp_runs"] / ps["runs"], 0.0)
    ps["mid_run_share"] = np.where(ps["runs"] > 0, ps["mid_runs"] / ps["runs"], 0.0)
    ps["death_run_share"] = np.where(ps["runs"] > 0, ps["death_runs"] / ps["runs"], 0.0)
    ps["top_score_share"] = np.where(ps["runs"] > 0, ps["highest_score"] / ps["runs"], 0.0)
    ps["cv_runs"] = np.where(ps["runs_per_inn"] > 0, ps["runs_std"] / ps["runs_per_inn"], 0.0)

    # Season run rank (1 = Orange Cap winner)
    ps = ps.sort_values(["season", "runs", "strike_rate"], ascending=[True, False, False])
    ps["season_rank"] = ps.groupby("season").cumcount() + 1
    ps["is_orange_cap"] = (ps["season_rank"] == 1).astype(int)

    return ps.reset_index(drop=True)


def compute_season_environment(matches: pd.DataFrame, reg: pd.DataFrame) -> pd.DataFrame:
    """Summarize overall IPL batting environment per season (context for run-scoring eras)."""
    env = (
        reg.groupby("season", as_index=False)
        .agg(
            matches=("match_id", "nunique"),
            total_runs=("total_run", "sum"),
            total_bat_runs=("batsman_run", "sum"),
            total_balls=("is_ball_faced", "sum"),
            total_fours=("is_four", "sum"),
            total_sixes=("is_six", "sum"),
            total_dots=("is_batter_dot", "sum"),
            pp_runs=("pp_runs", "sum"),
            mid_runs=("mid_runs", "sum"),
            death_runs=("death_runs", "sum"),
        )
    )
    env["avg_runs_per_match"] = env["total_runs"] / env["matches"]
    env["avg_runs_per_team_inn"] = env["total_runs"] / (2 * env["matches"])
    env["league_sr"] = (env["total_bat_runs"] / env["total_balls"]) * 100.0
    env["league_boundary_pct"] = (
        (4 * env["total_fours"] + 6 * env["total_sixes"]) / env["total_bat_runs"]
    ) * 100.0
    env["sixes_per_match"] = env["total_sixes"] / env["matches"]
    env["fours_per_match"] = env["total_fours"] / env["matches"]
    env["dot_pct"] = (env["total_dots"] / env["total_balls"]) * 100.0
    return env
