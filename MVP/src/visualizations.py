"""
visualizations.py
=================
Generates clean, publication-grade Matplotlib/Seaborn charts (300 DPI)
for the IPL All-Time Best MVP Analysis (2008-2026).

Charts saved to visualizations/:
  01_runs_comparison.png
  02_wickets_comparison.png
  03_batting_strike_rate.png
  04_bowling_economy.png
  05_batting_vs_bowling_contribution.png
  06_season_dominance.png
  07_top_10_ranking.png
  08_all_19_overall_ranking.png
  09_era_scoring_evolution.png
  10_sensitivity_and_unique_players.png
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
VIZ_DIR = ROOT / "visualizations"

# Cohesive executive color palette
ROLE_COLORS = {
    "All-Rounder": "#0F766E",              # Teal
    "Batter": "#1D4ED8",                   # Royal Blue
    "Batter / Part-time Bowler": "#6366F1", # Indigo
    "Wicketkeeper-Batter": "#D97706",      # Amber
    "Bowler": "#BE123C",                   # Crimson
}

COMPONENT_COLORS = {
    "Batting (35%)": "#1D4ED8",
    "Bowling (35%)": "#BE123C",
    "Dominance (15%)": "#0F766E",
    "Team Impact (10%)": "#D97706",
    "Fielding (5%)": "#64748B",
}

BG_COLOR = "#F8FAFC"
GRID_COLOR = "#CBD5E1"
TEXT_COLOR = "#0F172A"
MUTED_COLOR = "#475569"


def set_style():
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": BG_COLOR,
        "axes.edgecolor": "#94A3B8",
        "axes.linewidth": 0.8,
        "axes.labelcolor": TEXT_COLOR,
        "axes.titlecolor": TEXT_COLOR,
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.labelweight": "bold",
        "xtick.color": TEXT_COLOR,
        "ytick.color": TEXT_COLOR,
        "grid.color": GRID_COLOR,
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "grid.alpha": 0.8,
        "font.family": "DejaVu Sans",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


def label_season(row):
    return f"{row['player']} ({int(row['season'])})"


def add_role_legend(ax, loc="lower right"):
    handles = [
        mpatches.Patch(color=c, label=r)
        for r, c in ROLE_COLORS.items()
    ]
    ax.legend(handles=handles, title="Primary Role", loc=loc, fontsize=8.5,
              title_fontsize=9, frameon=True, facecolor="white", edgecolor="#CBD5E1")


def chart_01_runs(df):
    d = df.sort_values("runs", ascending=True).copy()
    labels = [label_season(r) for _, r in d.iterrows()]
    colors = [ROLE_COLORS[r] for r in d["primary_role"]]

    fig, ax = plt.subplots(figsize=(11.5, 7.6))
    bars = ax.barh(labels, d["runs"], color=colors, edgecolor="white", linewidth=0.5, height=0.72)

    for bar, (_, r) in zip(bars, d.iterrows()):
        w = bar.get_width()
        extra = " ★ Orange Cap" if r["won_orange_cap"] else ""
        ax.text(w + 10, bar.get_y() + bar.get_height() / 2,
                f"{int(w)}  ({r['runs_per_match']:.1f}/m){extra}",
                va="center", ha="left", fontsize=8.3, color=TEXT_COLOR, fontweight="medium")

    ax.set_xlim(0, 1180)
    ax.set_xlabel("Total Runs Scored in MVP-Winning Season")
    ax.set_title("Runs Scored by All 19 IPL MVP Winners (2008–2026)", pad=14)
    ax.text(0, -0.095, "Source: Official IPL / ESPNcricinfo / IPLT20 season archives. ★ indicates Orange Cap winner in the same season.",
            transform=ax.transAxes, fontsize=8.2, color=MUTED_COLOR, style="italic")
    ax.grid(axis="y", visible=False)
    add_role_legend(ax, loc="lower right")
    fig.savefig(VIZ_DIR / "01_runs_comparison.png")
    plt.close(fig)


def chart_02_wickets(df):
    d = df[df["wickets"] > 0].sort_values("wickets", ascending=True).copy()
    labels = [label_season(r) for _, r in d.iterrows()]
    colors = [ROLE_COLORS[r] for r in d["primary_role"]]

    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    bars = ax.barh(labels, d["wickets"], color=colors, edgecolor="white", linewidth=0.5, height=0.68)

    for bar, (_, r) in zip(bars, d.iterrows()):
        w = bar.get_width()
        extra = " ★ Purple Cap" if r["won_purple_cap"] else ""
        ax.text(w + 0.45, bar.get_y() + bar.get_height() / 2,
                f"{int(w)} wkts  ({r['wkts_pm']:.2f}/m, Econ {r['economy']:.2f}){extra}",
                va="center", ha="left", fontsize=8.5, color=TEXT_COLOR)

    ax.set_xlim(0, 44)
    ax.set_xlabel("Total Wickets Taken in MVP-Winning Season")
    ax.set_title("Wickets Taken by IPL MVP Winners Who Bowled (12 of 19 Seasons)", pad=14)
    ax.text(0, -0.11, "Note: 7 MVP winners did not bowl (Gilchrist 2009, Tendulkar 2010, Kohli 2016, Buttler 2022, Gill 2023, SKY 2025, Sooryavanshi 2026).",
            transform=ax.transAxes, fontsize=8.1, color=MUTED_COLOR, style="italic")
    ax.grid(axis="y", visible=False)
    # Filtered legend
    present_roles = d["primary_role"].unique()
    handles = [mpatches.Patch(color=ROLE_COLORS[r], label=r) for r in present_roles]
    ax.legend(handles=handles, title="Primary Role", loc="lower right", fontsize=8.5,
              title_fontsize=9, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    fig.savefig(VIZ_DIR / "02_wickets_comparison.png")
    plt.close(fig)


def chart_03_strike_rate(df):
    d = df[df["balls_faced"].fillna(0) >= 40].sort_values("strike_rate", ascending=True).copy()
    labels = [label_season(r) for _, r in d.iterrows()]
    y = np.arange(len(d))

    fig, ax = plt.subplots(figsize=(11.5, 7.6))
    # Connecting dumbbell: season average SR -> player SR
    for i, (_, r) in enumerate(d.iterrows()):
        ax.plot([r["season_avg_sr"], r["strike_rate"]], [i, i],
                color="#94A3B8", linewidth=2.2, zorder=1)
        ax.scatter(r["season_avg_sr"], i, color="#64748B", s=65, zorder=2,
                   label="Season Avg SR (Implied)" if i == 0 else "")
        ax.scatter(r["strike_rate"], i, color=ROLE_COLORS[r["primary_role"]], s=110,
                   edgecolor="white", linewidth=0.8, zorder=3)
        delta = r["strike_rate"] - r["season_avg_sr"]
        sign = "+" if delta >= 0 else ""
        label_x = max(r["strike_rate"], r["season_avg_sr"]) + 2.8
        ax.text(label_x, i, f"{r['strike_rate']:.1f}  ({sign}{delta:.1f} vs par)",
                va="center", ha="left", fontsize=8.4, color=TEXT_COLOR)

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(110, 285)
    ax.set_xlabel("Strike Rate (Runs per 100 Balls Faced)")
    ax.set_title("MVP Batting Strike Rate vs. Season Average Scoring Pace (2008–2026)", pad=14)
    ax.text(0, -0.095, "Note: Excludes Sunil Narine (2012; 9 runs, negligible batting sample). Gray dots = implied league avg SR (Season RPO × 100 / 6).",
            transform=ax.transAxes, fontsize=8.1, color=MUTED_COLOR, style="italic")
    ax.grid(axis="y", visible=False)

    handles = [plt.Line2D([0], [0], marker="o", color="w", label="Season Avg SR",
                          markerfacecolor="#64748B", markersize=8)]
    for r in d["primary_role"].unique():
        handles.append(plt.Line2D([0], [0], marker="o", color="w", label=r,
                                  markerfacecolor=ROLE_COLORS[r], markersize=9))
    ax.legend(handles=handles, loc="lower right", fontsize=8.4, frameon=True,
              facecolor="white", edgecolor="#CBD5E1")
    fig.savefig(VIZ_DIR / "03_batting_strike_rate.png")
    plt.close(fig)


def chart_04_economy(df):
    d = df[df["balls_bowled"] >= 60].sort_values("economy", ascending=False).copy()
    labels = [label_season(r) for _, r in d.iterrows()]
    y = np.arange(len(d))

    fig, ax = plt.subplots(figsize=(11.0, 6.4))
    for i, (_, r) in enumerate(d.iterrows()):
        better = r["economy"] <= r["season_avg_rpo"]
        line_col = "#0F766E" if better else "#DC2626"
        ax.plot([r["season_avg_rpo"], r["economy"]], [i, i], color=line_col, linewidth=2.6, zorder=1)
        ax.scatter(r["season_avg_rpo"], i, color="#64748B", s=70, zorder=2,
                   label="Season Avg RPO" if i == 0 else "")
        ax.scatter(r["economy"], i, color=ROLE_COLORS[r["primary_role"]], s=115,
                   edgecolor="white", linewidth=0.9, zorder=3)
        saved = r["season_avg_rpo"] - r["economy"]
        sign = "+" if saved >= 0 else ""
        # Place label on the side away from the season average line for readability
        if r["economy"] < r["season_avg_rpo"]:
            ax.text(r["economy"] - 0.12, i, f"{r['economy']:.2f} ({sign}{saved:.2f} saved/ov)",
                    va="center", ha="right", fontsize=8.3, color=TEXT_COLOR)
        else:
            ax.text(r["economy"] + 0.12, i, f"{r['economy']:.2f} ({saved:.2f}/ov)",
                    va="center", ha="left", fontsize=8.3, color="#991B1B")

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(3.5, 11.4)
    ax.set_xlabel("Economy Rate (Runs Conceded per Over) — Lower is Better")
    ax.set_title("MVP Bowling Economy vs. Season Average Run Rate (≥ 10 Overs Bowled)", pad=14)
    ax.text(0, -0.11, "Note: Excludes Maxwell 2014 (3.0 ov, 12.00 econ) & 7 non-bowlers. Teal lines = tighter than season par; red = more expensive.",
            transform=ax.transAxes, fontsize=8.1, color=MUTED_COLOR, style="italic")
    ax.grid(axis="y", visible=False)

    handles = [
        plt.Line2D([0], [0], marker="o", color="w", label="Season Avg RPO",
                   markerfacecolor="#64748B", markersize=8),
        plt.Line2D([0], [0], color="#0F766E", lw=2.5, label="Better than season par"),
        plt.Line2D([0], [0], color="#DC2626", lw=2.5, label="Above season par"),
    ]
    ax.legend(handles=handles, loc="lower left", fontsize=8.5, frameon=True,
              facecolor="white", edgecolor="#CBD5E1")
    fig.savefig(VIZ_DIR / "04_bowling_economy.png")
    plt.close(fig)


def chart_05_bat_vs_bowl(df):
    fig, ax = plt.subplots(figsize=(11.2, 7.6))
    # Quadrant background tinting
    ax.axvline(40, color="#94A3B8", linestyle="--", linewidth=1.0, zorder=0)
    ax.axhline(30, color="#94A3B8", linestyle="--", linewidth=1.0, zorder=0)
    ax.text(97, 89, "Elite Two-Way Zone", ha="right", va="top", fontsize=9,
            color="#0F766E", fontweight="bold", alpha=0.85)
    ax.text(97, 22, "Specialist Batting Giants\n(y = 0, did not bowl)", ha="right", va="top", fontsize=8.5,
            color="#1D4ED8", fontweight="bold", alpha=0.85)
    ax.text(2.5, 89, "Specialist Bowling Giants", ha="left", va="top", fontsize=9,
            color="#BE123C", fontweight="bold", alpha=0.85)

    for _, r in df.iterrows():
        size = 60 + (r["composite_score"] - 25) * 9.5
        ax.scatter(r["batting_score"], r["bowling_score"], s=max(size, 65),
                   color=ROLE_COLORS[r["primary_role"]], alpha=0.88,
                   edgecolor="white", linewidth=1.2, zorder=3)

    # Smart staggered label positions with thin leader lines where clustered near y=0
    label_specs = {
        2011: (91.5, 42.0, "center"),   # Gayle
        2024: (28.0, 68.5, "right"),    # Narine 24
        2008: (52.5, 50.5, "center"),   # Watson 08
        2012: (7.5,  83.0, "left"),     # Narine 12
        2016: (82.0, 10.5, "center"),   # Kohli
        2019: (64.5, 22.0, "center"),   # Russell 19
        2013: (49.5, 24.5, "center"),   # Watson 13
        2018: (29.5, 51.5, "center"),   # Narine 18
        2017: (26.0, 38.0, "right"),    # Stokes
        2015: (41.0, 42.5, "right"),    # Russell 15
        2026: (72.0, 15.5, "center"),   # Sooryavanshi
        2014: (63.5, 9.5,  "left"),     # Maxwell
        2009: (50.5, 11.5, "center"),   # Gilchrist
        2020: (17.5, 72.5, "center"),   # Archer
        2021: (6.5,  57.5, "center"),   # Harshal
        2022: (56.0, -9.5, "center"),   # Buttler
        2023: (64.5, -13.5, "left"),    # Gill
        2010: (43.5, -9.5, "right"),    # Tendulkar
        2025: (45.0, -14.5, "center"),  # SKY
    }
    for _, r in df.iterrows():
        yr = int(r["season"])
        lx, ly, ha = label_specs.get(yr, (r["batting_score"] + 2, r["bowling_score"] + 3, "left"))
        short_name = r["player"].split()[-1]
        if short_name == "Yadav":
            short_name = "SKY"
        elif short_name == "Sooryavanshi":
            short_name = "Sooryavanshi"
        ax.annotate(
            f"{short_name} '{str(yr)[2:]}",
            xy=(r["batting_score"], r["bowling_score"]),
            xytext=(lx, ly),
            ha=ha, va="center",
            fontsize=7.8, color=TEXT_COLOR, fontweight="bold",
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.75, shrinkA=1, shrinkB=5),
            zorder=4,
        )

    ax.set_xlim(-6, 102)
    ax.set_ylim(-19, 94)
    ax.set_xlabel("Era-Adjusted Batting Score (0–100)")
    ax.set_ylabel("Era-Adjusted Bowling Score (0–100)")
    ax.set_title("Batting vs. Bowling Contribution of All 19 IPL MVP Winners", pad=14)
    ax.text(0, -0.095, "Bubble size scales with overall Composite MVP Score. Reference lines separate specialist giants from two-way all-rounders.",
            transform=ax.transAxes, fontsize=8.2, color=MUTED_COLOR, style="italic")
    add_role_legend(ax, loc="upper center")
    fig.savefig(VIZ_DIR / "05_batting_vs_bowling_contribution.png")
    plt.close(fig)


def chart_06_dominance(df):
    d = df.sort_values("season", ascending=True).copy()
    seasons = d["season"].astype(str)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.2, 8.2), sharex=True,
                                    gridspec_kw={"height_ratios": [1.25, 1.0], "hspace": 0.16})

    # Top panel: Cap-leader dominance (Orange Cap % + Purple Cap %)
    x = np.arange(len(d))
    w = 0.39
    b1 = ax1.bar(x - w/2, d["orange_cap_ratio"] * 100, width=w, color="#F59E0B",
                 edgecolor="white", label="Runs as % of Season Orange Cap")
    b2 = ax1.bar(x + w/2, d["purple_cap_ratio"] * 100, width=w, color="#7C3AED",
                 edgecolor="white", label="Wickets as % of Season Purple Cap")
    ax1.axhline(100, color="#0F172A", linestyle=":", linewidth=1.0, alpha=0.7)
    ax1.set_ylabel("% of Season Cap Leader")
    ax1.set_ylim(0, 118)
    ax1.set_title("Season-Wise Peer Dominance: Cap-Leader Share & Value Runs Above Par (2008–2026)", pad=12)
    ax1.legend(loc="upper left", ncol=2, fontsize=8.8, frameon=True, facecolor="white")

    # Bottom panel: Total Era-Adjusted Value Runs Added per Match (Batting Pace + Bowling Runs Saved)
    vals = d["total_value_runs_pm"]
    bar_cols = [ROLE_COLORS[r] for r in d["primary_role"]]
    bars = ax2.bar(x, vals, color=bar_cols, width=0.64, edgecolor="white")
    for bar, (_, r) in zip(bars, d.iterrows()):
        v = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2, v + 0.4, f"{v:.1f}",
                 ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=TEXT_COLOR)
    ax2.set_ylabel("Value Runs Added / Match\n(Era-Adjusted vs Par)")
    ax2.set_ylim(0, 23.0)
    short_labels = [f"{int(r['season'])}\n{r['player'].split()[-1][:6]}" for _, r in d.iterrows()]
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels, fontsize=7.8)
    ax2.grid(axis="x", visible=False)
    ax1.grid(axis="x", visible=False)

    ax2.text(0, -0.22, "Value Runs Added/Match = (Batting Runs Above Season Par + Bowling Runs Saved vs Season Par) × Era Factor / Matches.",
             transform=ax2.transAxes, fontsize=8.1, color=MUTED_COLOR, style="italic")
    fig.savefig(VIZ_DIR / "06_season_dominance.png")
    plt.close(fig)


def chart_07_top10(df):
    d = df.head(10).iloc[::-1].copy()
    labels = [f"#{int(r['rank'])}  {r['player']} ({int(r['season'])})" for _, r in d.iterrows()]

    # Stacked weighted contributions
    bat = 0.35 * d["batting_score"]
    bowl = 0.35 * d["bowling_score"]
    dom = 0.15 * d["dominance_score"]
    team = 0.10 * d["team_score"]
    field = 0.05 * d["fielding_score"]

    fig, ax = plt.subplots(figsize=(11.8, 6.8))
    y = np.arange(len(d))
    left = np.zeros(len(d))
    for name, vals in [
        ("Batting (35%)", bat.to_numpy()),
        ("Bowling (35%)", bowl.to_numpy()),
        ("Dominance (15%)", dom.to_numpy()),
        ("Team Impact (10%)", team.to_numpy()),
        ("Fielding (5%)", field.to_numpy()),
    ]:
        ax.barh(y, vals, left=left, color=COMPONENT_COLORS[name], edgecolor="white",
                linewidth=0.6, height=0.68, label=name)
        left += vals

    for i, total in enumerate(d["composite_score"]):
        ax.text(total + 0.9, i, f"{total:.2f}", va="center", ha="left",
                fontsize=9.2, fontweight="bold", color=TEXT_COLOR)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontweight="bold", fontsize=9.2)
    ax.set_xlim(0, 77)
    ax.set_xlabel("Weighted Composite MVP Score (0–100 Scale)")
    ax.set_title("Top 10 Greatest IPL MVP-Winning Seasons — Score Decomposition", pad=14)
    ax.legend(loc="lower right", ncol=2, fontsize=8.6, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    ax.grid(axis="y", visible=False)
    fig.savefig(VIZ_DIR / "07_top_10_ranking.png")
    plt.close(fig)


def chart_08_all19(df):
    d = df.iloc[::-1].copy()
    labels = [f"#{int(r['rank'])}  {r['player']} ({int(r['season'])}, {r['team_short']})" for _, r in d.iterrows()]

    bat = 0.35 * d["batting_score"]
    bowl = 0.35 * d["bowling_score"]
    dom = 0.15 * d["dominance_score"]
    team = 0.10 * d["team_score"]
    field = 0.05 * d["fielding_score"]

    fig, ax = plt.subplots(figsize=(12.2, 9.2))
    y = np.arange(len(d))
    left = np.zeros(len(d))
    for name, vals in [
        ("Batting (35%)", bat.to_numpy()),
        ("Bowling (35%)", bowl.to_numpy()),
        ("Dominance (15%)", dom.to_numpy()),
        ("Team Impact (10%)", team.to_numpy()),
        ("Fielding (5%)", field.to_numpy()),
    ]:
        ax.barh(y, vals, left=left, color=COMPONENT_COLORS[name], edgecolor="white",
                linewidth=0.5, height=0.72, label=name)
        left += vals

    for i, total in enumerate(d["composite_score"]):
        ax.text(total + 0.8, i, f"{total:.2f}", va="center", ha="left",
                fontsize=8.3, fontweight="bold", color=TEXT_COLOR)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.7)
    ax.set_xlim(0, 77)
    ax.set_xlabel("Weighted Composite MVP Score (0–100 Scale)")
    ax.set_title("Complete Ranking of All 19 IPL MVP-Winning Seasons (2008–2026)", pad=14)
    ax.legend(loc="lower right", ncol=2, fontsize=8.5, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    ax.grid(axis="y", visible=False)
    ax.text(0, -0.075, "Primary Balanced Model: 35% Batting + 35% Bowling + 15% Season Dominance + 10% Team Impact + 5% Fielding (era- & match-adjusted).",
            transform=ax.transAxes, fontsize=8.1, color=MUTED_COLOR, style="italic")
    fig.savefig(VIZ_DIR / "08_all_19_overall_ranking.png")
    plt.close(fig)


def chart_09_era_evolution(df):
    d = df.sort_values("season").copy()
    fig, ax = plt.subplots(figsize=(11.5, 5.4))

    ax.plot(d["season"], d["season_avg_rpo"], marker="o", linewidth=2.6, markersize=7,
            color="#1D4ED8", label="Season Avg Run Rate (RPO)")
    ax.fill_between(d["season"], d["season_avg_rpo"], 7.0, color="#1D4ED8", alpha=0.08)

    # Mark Impact Player rule & MVP system eras
    ax.axvline(2012.5, color="#64748B", linestyle="--", linewidth=1.2)
    ax.axvline(2022.5, color="#DC2626", linestyle="--", linewidth=1.2)
    ax.axvline(2025.5, color="#D97706", linestyle="--", linewidth=1.2)

    ax.text(2010.0, 10.12, "Pre-Points Era\n(2008–2012)", ha="center", fontsize=8.2, color="#475569", fontweight="bold")
    ax.text(2017.5, 10.12, "Standard MVP Points Era (2013–2025)", ha="center", fontsize=8.2, color="#475569", fontweight="bold")
    ax.text(2024.0, 7.22, "Impact Player Rule\n(2023+)", ha="center", fontsize=8.0, color="#DC2626", fontweight="bold")
    ax.text(2026.0, 10.12, "Bonus\n2026", ha="center", fontsize=7.6, color="#B45309", fontweight="bold")

    for _, r in d.iterrows():
        ax.text(r["season"], r["season_avg_rpo"] + 0.08, f"{r['season_avg_rpo']:.2f}",
                ha="center", va="bottom", fontsize=7.2, color=TEXT_COLOR)

    ax.set_xticks(d["season"])
    ax.set_xticklabels(d["season"].astype(str), rotation=45, ha="right", fontsize=8.5)
    ax.set_ylim(7.0, 10.55)
    ax.set_ylabel("League Average Runs Per Over (RPO)")
    ax.set_title("Why Era Normalization Matters: IPL Scoring Rate Evolution (2008–2026)", pad=14)
    ax.legend(loc="lower left", fontsize=9, frameon=True, facecolor="white")
    fig.savefig(VIZ_DIR / "09_era_scoring_evolution.png")
    plt.close(fig)


def chart_10_sensitivity_and_unique(sens_df, unique_df):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 7.2),
                                   gridspec_kw={"width_ratios": [1.38, 1.0], "wspace": 0.62})

    # Left: Sensitivity heatmap for Top 10
    top10 = sens_df.head(10).copy()
    row_labels = [f"{r['player'].split()[-1]} '{str(int(r['season']))[2:]}" for _, r in top10.iterrows()]
    scheme_cols = [c for c in top10.columns if c not in ("season", "player", "team_short")]
    short_cols = ["Bal.\n(35/35)", "2-Way\n(40/40)", "Bat\n(50/25)", "Bowl\n(25/50)",
                  "Dom+\nTrophy", "No\nTeam", "Peak\nDept", "Total\nVol."]
    mat = top10[scheme_cols].to_numpy()

    sns.heatmap(mat, annot=True, fmt="d", cmap="YlGnBu_r", vmin=1, vmax=16,
                xticklabels=short_cols, yticklabels=row_labels, cbar_kws={"label": "Rank (1 = Best)", "pad": 0.03},
                linewidths=0.6, linecolor="white", ax=ax1, annot_kws={"fontsize": 8.6, "fontweight": "bold"})
    ax1.set_title("Sensitivity Analysis: Top 10 Ranks\nAcross 8 Weighting Schemes", pad=12, fontsize=11.5)
    ax1.tick_params(axis="x", labelsize=7.9, rotation=0)
    ax1.tick_params(axis="y", labelsize=8.8, rotation=0)

    # Right: Unique Players cumulative vs average score
    u = unique_df.iloc[::-1].copy()
    ulabels = [f"{r['player']} ({int(r['titles'])}×)" for _, r in u.iterrows()]
    ucolors = ["#0F766E" if t == 3 else "#1D4ED8" if t == 2 else "#64748B" for t in u["titles"]]
    bars = ax2.barh(ulabels, u["cumulative_score"], color=ucolors, height=0.68, edgecolor="white")
    for bar, (_, r) in zip(bars, u.iterrows()):
        w = bar.get_width()
        ax2.text(w + 2.2, bar.get_y() + bar.get_height()/2,
                 f"{w:.1f}  (avg {r['avg_season_score']:.1f})",
                 va="center", ha="left", fontsize=7.8, color=TEXT_COLOR)
    ax2.set_xlim(0, 215)
    ax2.set_xlabel("Cumulative MVP-Season Composite Score")
    ax2.set_title("Unique IPL MVP Winners (15 Players)\nCumulative Score Across Winning Seasons", pad=12, fontsize=11.5)
    ax2.tick_params(axis="y", labelsize=8.2)
    ax2.grid(axis="y", visible=False)
    handles = [
        mpatches.Patch(color="#0F766E", label="3× Winner"),
        mpatches.Patch(color="#1D4ED8", label="2× Winner"),
        mpatches.Patch(color="#64748B", label="1× Winner"),
    ]
    ax2.legend(handles=handles, loc="lower right", fontsize=8.0, frameon=True, facecolor="white")

    fig.savefig(VIZ_DIR / "10_sensitivity_and_unique_players.png")
    plt.close(fig)


def main():
    set_style()
    VIZ_DIR.mkdir(parents=True, exist_ok=True)
    ranked = pd.read_csv(RESULTS_DIR / "ranking_19_seasons.csv")
    sens = pd.read_csv(RESULTS_DIR / "sensitivity_analysis.csv")
    unique = pd.read_csv(RESULTS_DIR / "ranking_unique_players.csv")

    chart_01_runs(ranked)
    chart_02_wickets(ranked)
    chart_03_strike_rate(ranked)
    chart_04_economy(ranked)
    chart_05_bat_vs_bowl(ranked)
    chart_06_dominance(ranked)
    chart_07_top10(ranked)
    chart_08_all19(ranked)
    chart_09_era_evolution(ranked)
    chart_10_sensitivity_and_unique(sens, unique)

    generated = sorted(VIZ_DIR.glob("*.png"))
    print(f"Generated {len(generated)} charts in {VIZ_DIR}:")
    for p in generated:
        print(f"  - {p.name} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
