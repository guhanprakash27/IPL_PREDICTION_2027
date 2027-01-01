"""
analysis.py
===========
Transparent, reproducible statistical analysis and ranking of all
19 official IPL MVP / Player of the Tournament winning seasons (2008-2026).

Key methodological principles:
  1. Era normalization using each season's average run rate (RPO) and
     implied league strike rate (season_avg_sr = RPO * 100 / 6).
  2. Per-match standardization so shorter campaigns (e.g., Gayle 2011: 12 matches,
     Stokes 2017: 12 matches) are compared fairly with 17-match seasons.
  3. Zero-anchored [0, 100] scaling for batting and bowling department scores
     so non-participants honestly score 0 in unused departments while top
     performers reach 100.
  4. Strict separation of 2008-2012 (pre-points), 2013-2025 (standard points),
     and 2026 (milestone-bonus points) when discussing official MVP points.
  5. Comprehensive sensitivity analysis (6 alternative schemes + 10,000 Monte Carlo
     Dirichlet weight perturbations) to prove rankings aren't rigged.

Outputs (saved to results/):
  - ranking_19_seasons.csv
  - ranking_unique_players.csv
  - repeated_winners_comparison.csv
  - sensitivity_analysis.csv
  - monte_carlo_stability.csv
  - department_leaders.csv
  - mvp_points_era_comparison.csv
  - analysis_summary.json
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "ipl_mvp_winners_2008_2026_clean.csv"
RESULTS_DIR = ROOT / "results"

# Primary balanced weights (sum = 1.00)
PRIMARY_WEIGHTS = {
    "batting": 0.35,
    "bowling": 0.35,
    "dominance": 0.15,
    "team": 0.10,
    "fielding": 0.05,
}

# Alternative schemes for robustness testing
ALT_SCHEMES = {
    "Balanced Primary (35/35/15/10/5)": PRIMARY_WEIGHTS,
    "Pure Two-Way Impact (40/40/10/5/5)": {
        "batting": 0.40,
        "bowling": 0.40,
        "dominance": 0.10,
        "team": 0.05,
        "fielding": 0.05,
    },
    "Batting-Leaning (50/25/15/5/5)": {
        "batting": 0.50,
        "bowling": 0.25,
        "dominance": 0.15,
        "team": 0.05,
        "fielding": 0.05,
    },
    "Bowling-Leaning (25/50/15/5/5)": {
        "batting": 0.25,
        "bowling": 0.50,
        "dominance": 0.15,
        "team": 0.05,
        "fielding": 0.05,
    },
    "Dominance & Trophy (25/25/25/20/5)": {
        "batting": 0.25,
        "bowling": 0.25,
        "dominance": 0.25,
        "team": 0.20,
        "fielding": 0.05,
    },
    "No Team Bonus (39/39/17/0/5)": {
        "batting": 0.39,
        "bowling": 0.39,
        "dominance": 0.17,
        "team": 0.00,
        "fielding": 0.05,
    },
}

TEAM_RESULT_SCORES = {
    "Champion": 100.0,
    "Runner-up": 80.0,
    "Qualifier 2 (3rd)": 65.0,
    "Eliminator (4th)": 50.0,
    "Group Stage (5th)": 30.0,
    "Group Stage (8th)": 15.0,
}


def scale_zero_to_100(series: pd.Series) -> pd.Series:
    """Scale non-negative values so 0 -> 0 and maximum -> 100."""
    clipped = series.clip(lower=0.0)
    max_val = clipped.max()
    if max_val <= 0 or pd.isna(max_val):
        return pd.Series(0.0, index=series.index)
    return (clipped / max_val) * 100.0


def compute_metrics_and_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Compute era-adjusted, per-match, dominance, and composite scores."""
    out = df.copy()
    ref_rpo = out["season_avg_rpo"].mean()  # 19-season baseline RPO
    out["ref_rpo"] = round(ref_rpo, 3)

    # ------------------------------------------------------------------
    # 1. BATTING PERFORMANCE (Era- and Match-Adjusted)
    # ------------------------------------------------------------------
    # Era-adjusted runs per match (scaled to mean 2008-2026 scoring rate)
    out["era_factor"] = ref_rpo / out["season_avg_rpo"]
    out["adj_runs"] = (out["runs"] * out["era_factor"]).round(2)
    out["adj_runs_pm"] = (out["adj_runs"] / out["matches"]).round(2)

    # Batting runs scored ABOVE an average batter in that season per match
    # Formula: (Runs - Balls_Faced * (Season_Avg_RPO / 6)) / Matches
    # Scaled by era factor so 2009 runs above par and 2026 runs above par are comparable.
    balls_faced_safe = out["balls_faced"].fillna(0)
    out["bat_runs_above_par"] = np.where(
        balls_faced_safe > 0,
        out["runs"] - balls_faced_safe * (out["season_avg_rpo"] / 6.0),
        0.0,
    )
    out["adj_bat_rap_pm"] = (out["bat_runs_above_par"] * out["era_factor"] / out["matches"]).round(2)

    # Relative strike rate (only meaningful when >= 40 balls faced)
    out["sr_above_season"] = np.where(
        balls_faced_safe >= 40,
        out["strike_rate"] - out["season_avg_sr"],
        np.nan,
    )

    # Era-adjusted batting average (set 0 for negligible batting samples < 40 balls)
    out["adj_bat_avg"] = np.where(
        (balls_faced_safe >= 40) & out["bat_avg"].notna(),
        out["bat_avg"] * out["era_factor"],
        0.0,
    )

    # Sub-components scaled [0, 100] anchored at 0:
    #   50% Volume (era-adjusted runs/match)
    #   30% Pace Value (era-adjusted runs above par/match)
    #   20% Consistency / Wicket Preservation (era-adjusted batting average)
    out["bat_vol_score"] = scale_zero_to_100(out["adj_runs_pm"])
    out["bat_pace_score"] = scale_zero_to_100(out["adj_bat_rap_pm"])
    out["bat_avg_score"] = scale_zero_to_100(out["adj_bat_avg"])
    out["batting_score"] = (
        0.50 * out["bat_vol_score"]
        + 0.30 * out["bat_pace_score"]
        + 0.20 * out["bat_avg_score"]
    ).round(2)

    # ------------------------------------------------------------------
    # 2. BOWLING PERFORMANCE (Era- and Match-Adjusted)
    # ------------------------------------------------------------------
    # Wickets per match scaled by season Purple Cap ratio context
    out["wkts_pm"] = (out["wickets"] / out["matches"]).round(3)

    # Bowling Runs Saved vs an average bowler in that exact season!
    # Formula: (Season_Avg_RPO * Overs_Decimal - Runs_Conceded)
    # Positive = conceded FEWER runs than league average; 0 = did not bowl.
    out["bowl_runs_saved"] = np.where(
        out["balls_bowled"] > 0,
        out["season_avg_rpo"] * (out["balls_bowled"] / 6.0) - out["runs_conceded"],
        0.0,
    )
    out["adj_bowl_runs_saved_pm"] = (
        out["bowl_runs_saved"] * out["era_factor"] / out["matches"]
    ).round(2)

    # Economy better than season average (positive = tighter than par; NaN if < 10 overs)
    out["econ_saved_vs_season"] = np.where(
        out["balls_bowled"] >= 60,
        out["season_avg_rpo"] - out["economy"],
        np.nan,
    )

    # Bowling Strike Rate efficiency score (wkts per 100 balls; natural 0 for non-bowlers)
    # Requires >= 10 overs (60 balls) to avoid tiny-sample distortion (e.g. Maxwell 1/18 balls)
    out["wkts_per_100_balls"] = np.where(
        out["balls_bowled"] >= 60,
        out["wickets"] / out["balls_bowled"] * 100.0,
        0.0,
    )

    # Sub-components scaled [0, 100] anchored at 0:
    #   45% Wicket Volume (wickets per match)
    #   35% Run Prevention (era-adjusted runs saved per match)
    #   20% Penetration Rate (wickets per 100 balls, >= 10 overs qualifier)
    out["bowl_wkt_score"] = scale_zero_to_100(out["wkts_pm"])
    out["bowl_econ_score"] = scale_zero_to_100(out["adj_bowl_runs_saved_pm"])
    out["bowl_sr_score"] = scale_zero_to_100(out["wkts_per_100_balls"])
    out["bowling_score"] = (
        0.45 * out["bowl_wkt_score"]
        + 0.35 * out["bowl_econ_score"]
        + 0.20 * out["bowl_sr_score"]
    ).round(2)

    # ------------------------------------------------------------------
    # 3. SEASON DOMINANCE (Relative to Peers in the SAME Season)
    # ------------------------------------------------------------------
    out["orange_cap_ratio"] = (out["runs"] / out["orange_cap_runs"]).round(4)
    out["purple_cap_ratio"] = (out["wickets"] / out["purple_cap_wkts"]).round(4)

    # Dual-cap proximity: rewards leading one discipline AND contributing in the other
    # without punishing pure specialists (max gets full credit, secondary gets half).
    out["raw_cap_dominance"] = (
        np.maximum(out["orange_cap_ratio"], out["purple_cap_ratio"])
        + 0.5 * np.minimum(out["orange_cap_ratio"], out["purple_cap_ratio"])
    )

    # Total Era-Adjusted Runs Created + Runs Saved vs Season Par (per match)
    # Gives a single intuitive cricket currency: "Runs of Value Added per Match"
    out["total_value_runs_pm"] = (
        out["adj_bat_rap_pm"] + out["adj_bowl_runs_saved_pm"]
    ).round(2)

    # Combine 60% cap-leader proximity + 40% total rate dominance above season par
    out["dom_cap_score"] = scale_zero_to_100(out["raw_cap_dominance"])
    out["dom_rate_score"] = scale_zero_to_100(out["total_value_runs_pm"])
    out["dominance_score"] = (
        0.60 * out["dom_cap_score"] + 0.40 * out["dom_rate_score"]
    ).round(2)

    # ------------------------------------------------------------------
    # 4. FIELDING CONTRIBUTION
    # ------------------------------------------------------------------
    # Catches + stumpings per match (run-outs excluded due to incomplete early archives)
    out["field_dismissals_pm"] = (out["total_fielding_dismissals"] / out["matches"]).round(3)
    out["fielding_score"] = scale_zero_to_100(out["field_dismissals_pm"]).round(2)

    # ------------------------------------------------------------------
    # 5. TEAM CAMPAIGN IMPACT
    # ------------------------------------------------------------------
    out["team_score"] = out["team_result"].map(TEAM_RESULT_SCORES)
    assert out["team_score"].notna().all(), "Unmapped team_result detected!"

    # ------------------------------------------------------------------
    # 6. COMPOSITE SCORE & RANKING
    # ------------------------------------------------------------------
    out["composite_score"] = compute_weighted_score(out, PRIMARY_WEIGHTS).round(2)

    # Also compute a "Best-Discipline Peak + Secondary Bonus" score for fairness check:
    # 50% primary department + 15% secondary department + 20% dominance + 10% team + 5% fielding
    best_dept = np.maximum(out["batting_score"], out["bowling_score"])
    sec_dept = np.minimum(out["batting_score"], out["bowling_score"])
    out["peak_specialist_score"] = (
        0.50 * best_dept
        + 0.15 * sec_dept
        + 0.20 * out["dominance_score"]
        + 0.10 * out["team_score"]
        + 0.05 * out["fielding_score"]
    ).round(2)

    # All-round balance index: geometric mean of batting and bowling scores (0 for specialists)
    out["all_round_index"] = np.sqrt(out["batting_score"] * out["bowling_score"]).round(2)

    # Total-season volume score (NO per-match division — robustness check for shorter seasons)
    t_bat = (
        0.50 * scale_zero_to_100(out["adj_runs"])
        + 0.30 * scale_zero_to_100(out["bat_runs_above_par"] * out["era_factor"])
        + 0.20 * scale_zero_to_100(out["adj_bat_avg"])
    )
    t_bowl = (
        0.45 * scale_zero_to_100(out["wickets"])
        + 0.35 * scale_zero_to_100(out["bowl_runs_saved"] * out["era_factor"])
        + 0.20 * scale_zero_to_100(out["wkts_per_100_balls"])
    )
    out["total_vol_bat_score"] = t_bat.round(2)
    out["total_vol_bowl_score"] = t_bowl.round(2)
    out["total_volume_score"] = (
        PRIMARY_WEIGHTS["batting"] * t_bat
        + PRIMARY_WEIGHTS["bowling"] * t_bowl
        + PRIMARY_WEIGHTS["dominance"] * out["dominance_score"]
        + PRIMARY_WEIGHTS["team"] * out["team_score"]
        + PRIMARY_WEIGHTS["fielding"] * out["fielding_score"]
    ).round(2)

    # Standardized per-match MVP points (ONLY where comparable data exists)
    out["std_mvp_pts_pm"] = np.where(
        out["reconstructed_std_mvp_pts"].notna(),
        (out["reconstructed_std_mvp_pts"] / out["matches"]).round(2),
        np.nan,
    )

    out = out.sort_values("composite_score", ascending=False).reset_index(drop=True)
    out["rank"] = np.arange(1, len(out) + 1)
    out["peak_spec_rank"] = out["peak_specialist_score"].rank(ascending=False, method="min").astype(int)
    out["total_vol_rank"] = out["total_volume_score"].rank(ascending=False, method="min").astype(int)

    # Also rank players by pure batting, pure bowling, fielding, dominance
    out["bat_rank"] = out["batting_score"].rank(ascending=False, method="min").astype(int)
    out["bowl_rank"] = out["bowling_score"].rank(ascending=False, method="min").astype(int)
    out["dom_rank"] = out["dominance_score"].rank(ascending=False, method="min").astype(int)
    out["all_round_rank"] = out["all_round_index"].rank(ascending=False, method="min").astype(int)
    out["field_rank"] = out["fielding_score"].rank(ascending=False, method="min").astype(int)

    return out


def compute_weighted_score(df: pd.DataFrame, weights: dict) -> pd.Series:
    return (
        weights["batting"] * df["batting_score"]
        + weights["bowling"] * df["bowling_score"]
        + weights["dominance"] * df["dominance_score"]
        + weights["team"] * df["team_score"]
        + weights["fielding"] * df["fielding_score"]
    )


def build_sensitivity_analysis(ranked_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare ranks across 6 deterministic schemes and 10,000 Monte Carlo weight draws."""
    sens = ranked_df[["season", "player", "team_short"]].copy()
    for scheme_name, w in ALT_SCHEMES.items():
        scores = compute_weighted_score(ranked_df, w)
        ranks = scores.rank(ascending=False, method="min").astype(int)
        sens[scheme_name] = ranks

    # Add Peak-Specialist & Total-Volume schemes
    sens["Best-Dept Peak (50/15/20/10/5)"] = ranked_df["peak_spec_rank"]
    sens["Total Season Volume (No /Match)"] = ranked_df["total_vol_rank"]

    # Monte Carlo Dirichlet perturbation around primary weights (alpha = 10 * w -> realistic spread)
    rng = np.random.default_rng(42)
    n_sims = 10000
    keys = ["batting", "bowling", "dominance", "team", "fielding"]
    alpha = np.array([PRIMARY_WEIGHTS[k] for k in keys]) * 12.0
    drawn_weights = rng.dirichlet(alpha, size=n_sims)

    score_matrix = ranked_df[[f"{k}_score" for k in keys]].to_numpy()  # (19, 5)
    sim_scores = score_matrix @ drawn_weights.T  # (19, n_sims)
    # Ranks per column (1 = best)
    order = np.argsort(-sim_scores, axis=0)
    rank_matrix = np.empty_like(order)
    rows_idx = np.arange(n_sims)[None, :]
    rank_matrix[order, rows_idx] = np.arange(1, len(ranked_df) + 1)[:, None]

    mc = pd.DataFrame(
        {
            "season": ranked_df["season"],
            "player": ranked_df["player"],
            "primary_rank": ranked_df["rank"],
            "primary_score": ranked_df["composite_score"],
            "mc_mean_rank": rank_matrix.mean(axis=1).round(2),
            "mc_median_rank": np.median(rank_matrix, axis=1).round(1),
            "mc_p05_rank": np.percentile(rank_matrix, 5, axis=1).round(1),
            "mc_p95_rank": np.percentile(rank_matrix, 95, axis=1).round(1),
            "pct_rank_1": (rank_matrix == 1).mean(axis=1).round(4) * 100.0,
            "pct_top_3": (rank_matrix <= 3).mean(axis=1).round(4) * 100.0,
            "pct_top_5": (rank_matrix <= 5).mean(axis=1).round(4) * 100.0,
        }
    )
    return sens, mc


def build_unique_player_ranking(ranked_df: pd.DataFrame) -> pd.DataFrame:
    """Combine multiple MVP-winning seasons per unique player (15 unique players)."""
    grouped = (
        ranked_df.groupby("player", as_index=False)
        .agg(
            titles=("season", "count"),
            seasons=("season", lambda s: ", ".join(str(x) for x in sorted(s))),
            teams=("team_short", lambda s: ", ".join(dict.fromkeys(s))),
            total_matches=("matches", "sum"),
            total_runs=("runs", "sum"),
            total_wickets=("wickets", "sum"),
            total_fours=("fours", "sum"),
            total_sixes=("sixes", "sum"),
            total_field_dismissals=("total_fielding_dismissals", "sum"),
            best_season_score=("composite_score", "max"),
            avg_season_score=("composite_score", "mean"),
            cumulative_score=("composite_score", "sum"),
            best_single_rank=("rank", "min"),
        )
    )
    grouped["avg_season_score"] = grouped["avg_season_score"].round(2)
    grouped["cumulative_score"] = grouped["cumulative_score"].round(2)
    grouped["best_season_score"] = grouped["best_season_score"].round(2)

    # Sort primarily by cumulative career MVP-season score (honoring multiple titles),
    # while also exposing avg_season_rank and best_season_rank!
    grouped = grouped.sort_values(
        ["cumulative_score", "best_season_score"], ascending=False
    ).reset_index(drop=True)
    grouped["career_rank"] = np.arange(1, len(grouped) + 1)
    grouped["avg_score_rank"] = grouped["avg_season_score"].rank(ascending=False, method="min").astype(int)
    grouped["peak_score_rank"] = grouped["best_season_score"].rank(ascending=False, method="min").astype(int)

    # Ensure exact count sanity check
    assert grouped["titles"].sum() == 19, "Unique player titles must sum to 19!"
    return grouped


def build_repeated_winners_comparison(ranked_df: pd.DataFrame) -> pd.DataFrame:
    """Detailed side-by-side table for the 3 multi-time MVP winners."""
    counts = ranked_df["player"].value_counts()
    multi_players = counts[counts > 1].index.tolist()
    rep = ranked_df[ranked_df["player"].isin(multi_players)].sort_values(
        ["player", "season"]
    )[
        [
            "player",
            "season",
            "team_short",
            "matches",
            "runs",
            "strike_rate",
            "wickets",
            "economy",
            "total_fielding_dismissals",
            "batting_score",
            "bowling_score",
            "dominance_score",
            "team_score",
            "composite_score",
            "rank",
            "team_result",
            "official_mvp_points",
        ]
    ].copy()
    return rep


def build_department_leaders(ranked_df: pd.DataFrame) -> pd.DataFrame:
    """Identify the best winning season in each major category."""
    rows = [
        ("Overall Composite (Primary)", ranked_df.sort_values("composite_score", ascending=False).iloc[0], "composite_score"),
        ("Greatest Batting Season (Model)", ranked_df.sort_values("batting_score", ascending=False).iloc[0], "batting_score"),
        ("Most Runs in a Season", ranked_df.sort_values("runs", ascending=False).iloc[0], "runs"),
        ("Highest Batting Strike Rate", ranked_df.sort_values("strike_rate", ascending=False).iloc[0], "strike_rate"),
        ("Greatest Bowling Season (Model)", ranked_df.sort_values("bowling_score", ascending=False).iloc[0], "bowling_score"),
        ("Most Wickets in a Season", ranked_df.sort_values("wickets", ascending=False).iloc[0], "wickets"),
        ("Best Bowling Economy (>=10 ov)", ranked_df[ranked_df["balls_bowled"] >= 60].sort_values("economy").iloc[0], "economy"),
        ("Best All-Round Balance (GeoMean)", ranked_df.sort_values("all_round_index", ascending=False).iloc[0], "all_round_index"),
        ("Most Value Runs Added / Match", ranked_df.sort_values("total_value_runs_pm", ascending=False).iloc[0], "total_value_runs_pm"),
        ("Highest Season Dominance", ranked_df.sort_values("dominance_score", ascending=False).iloc[0], "dominance_score"),
        ("Highest Fielding Dismissals", ranked_df.sort_values("total_fielding_dismissals", ascending=False).iloc[0], "total_fielding_dismissals"),
        ("Highest Standard-Era MVP Pts (2013-25)", ranked_df[ranked_df["season"].between(2013, 2025)].sort_values("official_mvp_points", ascending=False).iloc[0], "official_mvp_points"),
    ]
    out = pd.DataFrame(
        [
            {
                "category": cat,
                "season": int(r["season"]),
                "player": r["player"],
                "team": r["team_short"],
                "value": r[col],
                "metric": col,
            }
            for cat, r, col in rows
        ]
    )
    return out


def build_mvp_era_table(ranked_df: pd.DataFrame) -> pd.DataFrame:
    """Separate table comparing official MVP points strictly by era regime."""
    cols = [
        "season",
        "player",
        "team_short",
        "matches",
        "mvp_points_system",
        "official_mvp_points",
        "reconstructed_std_mvp_pts",
        "std_mvp_pts_pm",
        "notes",
    ]
    return ranked_df.sort_values("season")[cols].copy()


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH)
    ranked = compute_metrics_and_scores(df)
    sens, mc = build_sensitivity_analysis(ranked)
    unique_players = build_unique_player_ranking(ranked)
    repeated = build_repeated_winners_comparison(ranked)
    dept_leaders = build_department_leaders(ranked)
    era_table = build_mvp_era_table(ranked)

    # Save CSV outputs
    ranked.to_csv(RESULTS_DIR / "ranking_19_seasons.csv", index=False)
    unique_players.to_csv(RESULTS_DIR / "ranking_unique_players.csv", index=False)
    repeated.to_csv(RESULTS_DIR / "repeated_winners_comparison.csv", index=False)
    sens.to_csv(RESULTS_DIR / "sensitivity_analysis.csv", index=False)
    mc.to_csv(RESULTS_DIR / "monte_carlo_stability.csv", index=False)
    dept_leaders.to_csv(RESULTS_DIR / "department_leaders.csv", index=False)
    era_table.to_csv(RESULTS_DIR / "mvp_points_era_comparison.csv", index=False)

    # Summary JSON for quick reference & report consistency
    top1 = ranked.iloc[0]
    top2 = ranked.iloc[1]
    summary = {
        "total_seasons": int(len(ranked)),
        "unique_players": int(len(unique_players)),
        "repeated_winners": repeated["player"].unique().tolist(),
        "ref_rpo": float(ranked["ref_rpo"].iloc[0]),
        "primary_weights": PRIMARY_WEIGHTS,
        "greatest_season": {
            "season": int(top1["season"]),
            "player": top1["player"],
            "team": top1["team"],
            "composite_score": float(top1["composite_score"]),
            "margin_over_second": round(float(top1["composite_score"] - top2["composite_score"]), 2),
            "runner_up": f"{top2['player']} ({int(top2['season'])})",
        },
        "top_unique_player_cumulative": {
            "player": unique_players.iloc[0]["player"],
            "titles": int(unique_players.iloc[0]["titles"]),
            "seasons": unique_players.iloc[0]["seasons"],
            "cumulative_score": float(unique_players.iloc[0]["cumulative_score"]),
        },
    }
    with open(RESULTS_DIR / "analysis_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== FINAL RANKING OF ALL 19 IPL MVP SEASONS (2008-2026) ===")
    cols_show = [
        "rank",
        "season",
        "player",
        "team_short",
        "batting_score",
        "bowling_score",
        "dominance_score",
        "team_score",
        "fielding_score",
        "composite_score",
        "peak_spec_rank",
    ]
    print(ranked[cols_show].to_string(index=False))

    print("\n=== UNIQUE PLAYER RANKING (15 PLAYERS, 19 TITLES) ===")
    print(
        unique_players[
            [
                "career_rank",
                "player",
                "titles",
                "seasons",
                "cumulative_score",
                "avg_season_score",
                "best_season_score",
            ]
        ].to_string(index=False)
    )

    print("\n=== SENSITIVITY ANALYSIS (RANK UNDER ALTERNATIVE SCHEMES) ===")
    print(sens.head(10).to_string(index=False))

    print("\n=== MONTE CARLO RANK STABILITY (10,000 WEIGHT DRAWS) ===")
    print(mc.head(10).to_string(index=False))

    print("\n=== DEPARTMENT LEADERS ===")
    print(dept_leaders.to_string(index=False))


if __name__ == "__main__":
    main()
