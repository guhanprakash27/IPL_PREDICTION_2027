"""Stage 1-3: Historical IPL Batting Analysis, Orange Cap Winners & Recent Form (2022-2026).

Produces:
- Tables in outputs/tables/:
    * player_season_stats.csv
    * season_environment.csv
    * orange_cap_winners.csv
    * orange_cap_vs_contenders.csv
    * all_time_top_scorers.csv
    * recent_form_2022_2026.csv
- Charts in outputs/charts/:
    * 01_orange_cap_winning_runs.png
    * 02_era_scoring_evolution.png
    * 03_orange_cap_vs_contenders.png
    * 04_runs_vs_sr_and_rpi.png
    * 05_recent_form_trends_2022_2026.png
"""

from __future__ import annotations

import os
from src.config import (
    CHARTS_DIR,
    TABLES_DIR,
    MPL_DIR,
    ORANGE_PRIMARY,
    ORANGE_DARK,
    NAVY,
    SLATE,
    TEAL,
    GOLD,
    LIGHT_BG,
    GRID_COLOR,
)

os.environ["MPLCONFIGDIR"] = str(MPL_DIR)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.cricket_utils import (
    load_clean_data,
    compute_player_season_stats,
    compute_season_environment,
)


def apply_style():
    sns.set_theme(style="whitegrid")
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": LIGHT_BG,
        "axes.edgecolor": GRID_COLOR,
        "grid.color": GRID_COLOR,
        "grid.linewidth": 0.7,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "font.size": 9.5,
    })


def plot_orange_cap_winning_runs(winners: pd.DataFrame, runners_up: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(13.5, 6.2))
    seasons = winners["season"].values
    x = np.arange(len(seasons))
    w_runs = winners["runs"].values
    r_runs = runners_up["runs"].values

    bars = ax.bar(x - 0.18, w_runs, width=0.36, color=ORANGE_PRIMARY, edgecolor=ORANGE_DARK, label="Orange Cap Winner")
    ax.bar(x + 0.18, r_runs, width=0.36, color=NAVY, alpha=0.72, label="Runner-Up (#2)")

    avg_win = np.mean(w_runs)
    ax.axhline(avg_win, color=TEAL, linestyle="--", linewidth=1.5, label=f"Historical Avg Winning Runs ({avg_win:.0f})")

    # Annotate winner name & run total
    for i, (runs, name) in enumerate(zip(w_runs, winners["batter"])):
        short = name.split()[-1] if len(name) > 12 else name
        ax.text(
            x[i] - 0.18, runs + 18, f"{runs}\n{short}", ha="center", va="bottom",
            fontsize=6.8, fontweight="bold", color=ORANGE_DARK,
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.82),
        )

    ax.set_xticks(x)
    ax.set_xticklabels(seasons, rotation=0)
    ax.set_ylim(0, 1140)
    ax.set_ylabel("Total Runs in Season")
    ax.set_xlabel("IPL Season")
    ax.set_title("Season-wise IPL Orange Cap Winning Runs vs Runner-Up (2008–2026)")
    ax.legend(loc="upper left", frameon=True, facecolor="white")
    fig.text(
        0.5, 0.01,
        "Analytical Question: How many runs does it typically take to win the Orange Cap, and how much did the modern era raise the bar?",
        ha="center", fontsize=8.8, style="italic", color=SLATE,
    )
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(CHARTS_DIR / "01_orange_cap_winning_runs.png", dpi=180)
    plt.close(fig)


def plot_era_scoring_evolution(env: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Left: Avg runs per match + sixes per match
    ax = axes[0]
    ax.plot(env["season"], env["avg_runs_per_match"], marker="o", color=ORANGE_PRIMARY, linewidth=2.3, label="Avg Total Runs / Match")
    ax.axvspan(2022.5, 2026.5, color=GOLD, alpha=0.18, label="Impact Player / High-Scoring Era (2023–26)")
    ax.set_title("Scoring Inflation: Avg Match Total (2008–2026)")
    ax.set_xlabel("Season")
    ax.set_ylabel("Average Runs per Match (both innings)")
    ax.set_xticks(env["season"][::2])
    ax.legend(fontsize=8.5, loc="upper left", frameon=True, facecolor="white")

    # Right: League Strike Rate & Boundary %
    ax2 = axes[1]
    l1 = ax2.plot(env["season"], env["league_sr"], marker="s", color=NAVY, linewidth=2.2, label="League Strike Rate")
    ax2.set_xlabel("Season")
    ax2.set_ylabel("Strike Rate (Runs / 100 Balls)", color=NAVY)
    ax2.tick_params(axis="y", labelcolor=NAVY)
    ax2.set_xticks(env["season"][::2])

    ax2r = ax2.twinx()
    l2 = ax2r.plot(env["season"], env["league_boundary_pct"], marker="^", color=TEAL, linewidth=2.0, linestyle="--", label="Boundary Run %")
    ax2r.set_ylabel("Share of Bat Runs from 4s & 6s (%)", color=TEAL)
    ax2r.tick_params(axis="y", labelcolor=TEAL)
    ax2r.grid(False)
    ax2.set_title("Batting Tempo: Strike Rate & Boundary Share")

    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax2.legend(lines, labels, fontsize=8.5, loc="upper left", frameon=True, facecolor="white")

    fig.text(
        0.5, 0.01,
        "Cricket Insight: League-wide scoring jumped sharply from 2023–2026 (~370–390 runs/match vs ~310–330 earlier), raising the baseline for contenders.",
        ha="center", fontsize=8.8, style="italic", color=SLATE,
    )
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(CHARTS_DIR / "02_era_scoring_evolution.png", dpi=180)
    plt.close(fig)


def plot_orange_cap_vs_contenders(comp_df: pd.DataFrame):
    metrics = [
        ("innings", "Innings Batted"),
        ("runs_per_inn", "Runs per Innings"),
        ("avg_balls_per_inn", "Avg Balls / Innings"),
        ("strike_rate", "Strike Rate"),
        ("fifty_plus", "50+ Scores / Season"),
        ("avg_bat_pos", "Mean Batting Position"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.6))
    axes = axes.flatten()
    groups = comp_df["group"].tolist()
    colors = [ORANGE_PRIMARY, NAVY, TEAL]

    for ax, (col, label) in zip(axes, metrics):
        vals = comp_df[col].values
        bars = ax.bar(groups, vals, color=colors, width=0.58, edgecolor="white")
        ax.set_title(label, fontsize=11)
        ax.tick_params(axis="x", labelsize=8.5)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + (max(vals) * 0.025), f"{v:.1f}",
                    ha="center", va="bottom", fontsize=9, fontweight="bold", color=NAVY)
        ax.set_ylim(0, max(vals) * 1.18)

    fig.suptitle("What Separates Orange Cap Winners from Other Top Batters? (2008–2026 Averages)", fontsize=13.5, fontweight="bold", y=0.98)
    fig.text(
        0.5, 0.01,
        "Cricket Insight: Winners combine top-order entry (~1.6), high opportunity (~15.5 inn), longer crease stays (~34 balls/inn), and frequent 50+ scores.",
        ha="center", fontsize=8.8, style="italic", color=SLATE,
    )
    fig.tight_layout(rect=[0, 0.03, 1, 0.94])
    fig.savefig(CHARTS_DIR / "03_orange_cap_vs_contenders.png", dpi=180)
    plt.close(fig)


def plot_runs_vs_sr_and_rpi(ps: pd.DataFrame):
    # Filter to regular batters (at least 6 innings in a season)
    reg_b = ps[ps["innings"] >= 6].copy()
    non_win = reg_b[reg_b["is_orange_cap"] == 0]
    win = reg_b[reg_b["is_orange_cap"] == 1]

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.8))

    # Left: Runs per Innings vs Total Runs (proxy for Average vs Runs)
    ax = axes[0]
    ax.scatter(non_win["runs_per_inn"], non_win["runs"], alpha=0.28, s=26, color=SLATE, label="All Batters (≥6 inn)")
    ax.scatter(win["runs_per_inn"], win["runs"], s=85, color=ORANGE_PRIMARY, edgecolor=NAVY, linewidth=0.9, zorder=5, label="Orange Cap Winner")
    for _, r in win.nlargest(5, "runs").iterrows():
        ax.annotate(f"{r['batter']} ({int(r['season'])})", (r["runs_per_inn"], r["runs"]),
                    xytext=(5, 3), textcoords="offset points", fontsize=7.5, color=ORANGE_DARK, fontweight="bold")
    ax.set_xlabel("Runs per Innings (Efficiency per Opportunity)")
    ax.set_ylabel("Total Seasonal Runs")
    ax.set_title("Runs per Innings vs Total Seasonal Runs")
    ax.legend(loc="upper left", frameon=True, facecolor="white")

    # Right: Strike Rate vs Total Runs
    ax2 = axes[1]
    ax2.scatter(non_win["strike_rate"], non_win["runs"], alpha=0.28, s=26, color=SLATE, label="All Batters (≥6 inn)")
    ax2.scatter(win["strike_rate"], win["runs"], s=85, color=ORANGE_PRIMARY, edgecolor=NAVY, linewidth=0.9, zorder=5, label="Orange Cap Winner")
    for _, r in win.nlargest(5, "runs").iterrows():
        ax2.annotate(f"{r['batter']} ({int(r['season'])})", (r["strike_rate"], r["runs"]),
                     xytext=(5, 3), textcoords="offset points", fontsize=7.5, color=ORANGE_DARK, fontweight="bold")
    ax2.set_xlabel("Batting Strike Rate (Runs per 100 Balls)")
    ax2.set_ylabel("Total Seasonal Runs")
    ax2.set_title("Strike Rate vs Total Seasonal Runs")
    ax2.legend(loc="upper left", frameon=True, facecolor="white")

    fig.text(
        0.5, 0.01,
        "Note: Official batting average (Runs/Dismissals) is unavailable because deliveries.csv has no wicket columns; Runs/Innings is shown as the exact alternative.",
        ha="center", fontsize=8.5, style="italic", color=SLATE,
    )
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(CHARTS_DIR / "04_runs_vs_sr_and_rpi.png", dpi=180)
    plt.close(fig)


def plot_recent_form_trends(ps: pd.DataFrame):
    rec = ps[ps["season"] >= 2022].copy()
    # Select top 8 run scorers across 2022-2026
    top8_names = (
        rec.groupby("batter")["runs"].sum().sort_values(ascending=False).head(8).index.tolist()
    )
    # Also include 2026 Orange Cap winner V Suryavanshi for narrative completeness
    if "V Suryavanshi" not in top8_names:
        top8_names.append("V Suryavanshi")

    pivot = rec[rec["batter"].isin(top8_names)].pivot(index="batter", columns="season", values="runs")
    pivot = pivot.reindex(top8_names)

    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.8), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Left: line trajectories
    ax = axes[0]
    palette = sns.color_palette("tab10", len(top8_names))
    seasons = [2022, 2023, 2024, 2025, 2026]
    for name, color in zip(top8_names, palette):
        vals = [pivot.loc[name, s] if s in pivot.columns else np.nan for s in seasons]
        lw = 2.6 if name in ("Shubman Gill", "V Kohli", "B Sai Sudharsan", "V Suryavanshi") else 1.7
        ax.plot(seasons, vals, marker="o", linewidth=lw, color=color, label=name)
    ax.set_xticks(seasons)
    ax.set_ylabel("Total Runs in Season")
    ax.set_xlabel("Season")
    ax.set_title("5-Season Run Trajectories (Top 2022–2026 Scorers + 2026 Winner)")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8.3, frameon=True, facecolor="white")

    # Right: heatmap matrix
    ax2 = axes[1]
    sns.heatmap(
        pivot, annot=True, fmt=".0f", cmap="YlOrRd", linewidths=0.6,
        cbar_kws={"label": "Seasonal Runs"}, ax=ax2
    )
    ax2.set_title("Runs Matrix (2022–2026)")
    ax2.set_xlabel("Season")
    ax2.set_ylabel("")

    fig.text(
        0.5, 0.01,
        "Analytical Question: Which contenders show sustained multi-season volume vs sudden breakout surges (like V Suryavanshi's 776 in 2026)?",
        ha="center", fontsize=8.8, style="italic", color=SLATE,
    )
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(CHARTS_DIR / "05_recent_form_trends_2022_2026.png", dpi=180)
    plt.close(fig)


def main():
    apply_style()
    print("=" * 80)
    print("STAGES 1–3: HISTORICAL IPL ANALYSIS, ORANGE CAP WINNERS & RECENT FORM")
    print("=" * 80)

    matches, reg = load_clean_data()
    ps = compute_player_season_stats(matches, reg)
    env = compute_season_environment(matches, reg)

    ps.to_csv(TABLES_DIR / "player_season_stats.csv", index=False)
    env.to_csv(TABLES_DIR / "season_environment.csv", index=False)

    # Stage 1 summary
    print(f"\n1. DATASET TOTALS (Regular innings, excluding super overs)")
    print(f"   Seasons: {env['season'].min()}–{env['season'].max()} ({len(env)} seasons)")
    print(f"   Matches: {env['matches'].sum():,} | Player-Seasons: {len(ps):,} | Unique Batters: {ps['batter'].nunique()}")
    print(f"   2008–2022 Avg Runs/Match: {env[env['season'] <= 2022]['avg_runs_per_match'].mean():.1f}")
    print(f"   2023–2026 Avg Runs/Match: {env[env['season'] >= 2023]['avg_runs_per_match'].mean():.1f}")
    print(f"   2008–2022 League SR     : {env[env['season'] <= 2022]['league_sr'].mean():.1f}")
    print(f"   2023–2026 League SR     : {env[env['season'] >= 2023]['league_sr'].mean():.1f}")

    # All-time top 15
    all_time = (
        ps.groupby("batter", as_index=False)
        .agg(
            seasons=("season", "nunique"),
            innings=("innings", "sum"),
            runs=("runs", "sum"),
            balls_faced=("balls_faced", "sum"),
            fours=("fours", "sum"),
            sixes=("sixes", "sum"),
            fifties=("fifties", "sum"),
            hundreds=("hundreds", "sum"),
            highest_score=("highest_score", "max"),
            orange_caps=("is_orange_cap", "sum"),
        )
    )
    all_time["runs_per_inn"] = all_time["runs"] / all_time["innings"]
    all_time["strike_rate"] = (all_time["runs"] / all_time["balls_faced"]) * 100.0
    all_time = all_time.sort_values("runs", ascending=False).head(15)
    all_time.to_csv(TABLES_DIR / "all_time_top_scorers.csv", index=False)
    print("\n2. ALL-TIME TOP 10 RUN SCORERS (2008–2026)")
    print(all_time[["batter", "seasons", "innings", "runs", "runs_per_inn", "strike_rate", "fifties", "hundreds", "orange_caps"]].head(10).to_string(index=False))

    # Stage 2: Orange Cap Winners
    winners = ps[ps["season_rank"] == 1].sort_values("season").copy()
    runners_up = ps[ps["season_rank"] == 2].sort_values("season").copy()
    winners = winners.merge(
        runners_up[["season", "batter", "runs"]].rename(columns={"batter": "runner_up", "runs": "runner_up_runs"}),
        on="season",
        how="left",
    )
    winners["win_margin"] = winners["runs"] - winners["runner_up_runs"]
    winners.to_csv(TABLES_DIR / "orange_cap_winners.csv", index=False)

    print("\n3. HISTORICAL ORANGE CAP WINNERS (2008–2026)")
    cols_show = ["season", "batter", "team", "innings", "runs", "runs_per_inn", "strike_rate", "fours", "sixes", "fifties", "hundreds", "highest_score", "avg_bat_pos", "win_margin"]
    print(winners[cols_show].to_string(index=False))

    # Comparison: Winners (#1) vs Top 2-10 vs Other regulars (11+ with >=6 inn)
    def summarize_group(df: pd.DataFrame, label: str) -> dict:
        return {
            "group": label,
            "n_player_seasons": len(df),
            "runs": df["runs"].mean(),
            "innings": df["innings"].mean(),
            "runs_per_inn": df["runs_per_inn"].mean(),
            "avg_balls_per_inn": df["avg_balls_per_inn"].mean(),
            "strike_rate": df["strike_rate"].mean(),
            "boundary_pct": df["boundary_pct"].mean(),
            "fifty_plus": df["fifty_plus"].mean(),
            "hundreds": df["hundreds"].mean(),
            "top_score_share": df["top_score_share"].mean() * 100.0,
            "avg_bat_pos": df["avg_bat_pos"].mean(),
        }

    comp_df = pd.DataFrame([
        summarize_group(ps[ps["season_rank"] == 1], "Orange Cap\n(#1)"),
        summarize_group(ps[ps["season_rank"].between(2, 10)], "Contenders\n(#2–#10)"),
        summarize_group(ps[(ps["season_rank"] > 10) & (ps["innings"] >= 6)], "Other Regulars\n(#11+, ≥6 inn)"),
    ])
    comp_df.to_csv(TABLES_DIR / "orange_cap_vs_contenders.csv", index=False)
    print("\n4. ORANGE CAP WINNERS VS CONTENDERS VS OTHER REGULARS")
    print(comp_df.round(2).to_string(index=False))

    # Stage 3: Recent Form (2022–2026)
    rec = ps[ps["season"] >= 2022].copy()
    rec_agg = (
        rec.groupby("batter", as_index=False)
        .agg(
            seasons_played=("season", "nunique"),
            innings=("innings", "sum"),
            runs=("runs", "sum"),
            balls_faced=("balls_faced", "sum"),
            fours=("fours", "sum"),
            sixes=("sixes", "sum"),
            fifty_plus=("fifty_plus", "sum"),
            hundreds=("hundreds", "sum"),
            highest_score=("highest_score", "max"),
            avg_bat_pos=("avg_bat_pos", "mean"),
        )
    )
    rec_agg["runs_per_inn"] = rec_agg["runs"] / rec_agg["innings"]
    rec_agg["strike_rate"] = (rec_agg["runs"] / rec_agg["balls_faced"]) * 100.0
    rec_agg["boundary_pct"] = ((4 * rec_agg["fours"] + 6 * rec_agg["sixes"]) / rec_agg["runs"]) * 100.0

    # Linear trend slope (runs/year) for players with >= 3 seasons in 2022-2026
    slopes = {}
    for batter, grp in rec.groupby("batter"):
        if len(grp) >= 3:
            s = np.polyfit(grp["season"].values, grp["runs"].values, 1)[0]
            slopes[batter] = float(s)
        else:
            slopes[batter] = np.nan
    rec_agg["runs_trend_slope"] = rec_agg["batter"].map(slopes)

    # Latest team (2026 or most recent)
    latest_team = (
        rec.sort_values("season").groupby("batter", as_index=False)["team"].last()
    )
    rec_agg = rec_agg.merge(latest_team, on="batter", how="left")
    rec_top = rec_agg.sort_values("runs", ascending=False).head(30)
    rec_top.to_csv(TABLES_DIR / "recent_form_2022_2026.csv", index=False)

    print("\n5. RECENT FORM: TOP 15 RUN SCORERS (2022–2026)")
    print(rec_top[["batter", "team", "seasons_played", "innings", "runs", "runs_per_inn", "strike_rate", "boundary_pct", "fifty_plus", "runs_trend_slope"]].head(15).round(2).to_string(index=False))

    # Generate charts
    plot_orange_cap_winning_runs(winners, runners_up)
    plot_era_scoring_evolution(env)
    plot_orange_cap_vs_contenders(comp_df)
    plot_runs_vs_sr_and_rpi(ps)
    plot_recent_form_trends(ps)
    print(f"\nSaved 5 EDA charts to {CHARTS_DIR} and 6 tables to {TABLES_DIR}.")


if __name__ == "__main__":
    main()
