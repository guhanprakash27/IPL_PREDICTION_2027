"""Stage 8: Generate 12 publication-quality cricket analytics charts (Dark Navy + Royal Purple theme)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config

os.environ["MPLCONFIGDIR"] = str(config.MPL_CONFIG_DIR)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns

# Clean global matplotlib styling matching the reference report
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.8,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.titlecolor": config.NAVY_DARK,
    "axes.labelsize": 9.2,
    "axes.labelcolor": config.SLATE_DARK,
    "xtick.color": config.SLATE_MID,
    "ytick.color": config.SLATE_MID,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 7.8,
    "figure.facecolor": config.WHITE,
    "axes.facecolor": config.WHITE,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "-",
    "grid.linewidth": 0.6,
    "savefig.dpi": 260,
    "savefig.bbox": "tight",
    "savefig.facecolor": config.WHITE,
})

SHORT_FEAT_LABELS = {
    "prev_wickets": "Last Season Wkts",
    "prev_wkts_per_inn": "Last Season Wkts/Inn",
    "prev_innings": "Last Season Innings",
    "prev_balls": "Last Season Balls",
    "prev_balls_per_inn": "Last Season Balls/Inn",
    "prev_econ": "Last Season Economy",
    "prev_bowl_avg": "Last Season Bowl Avg",
    "prev_bowl_sr": "Last Season Bowl SR",
    "prev_dot_pct": "Last Season Dot %",
    "prev_maidens": "Last Season Maidens",
    "prev_boundary_runs_pct": "Last Season Bdy %",
    "prev_extras_per_over": "Extras / Over",
    "prev_wicketless_rate": "Wicketless Inn %",
    "prev_wkts_std": "Wkts Std Dev",
    "prev_top_inn_wkt_share": "Top-Inn Wkt Share",
    "prev_pp_share": "Powerplay Over Share",
    "prev_mid_share": "Middle Over Share",
    "prev_death_share": "Death Over Share",
    "prev_3w_plus": "Last Season 3W+ Hauls",
    "recent_avg_wkts_2y": "2Y Avg Wickets",
    "recent_avg_wkts_3y": "3Y Avg Wickets",
    "recent_avg_econ_3y": "3Y Avg Economy",
    "recent_avg_sr_3y": "3Y Avg Strike Rate",
    "recent_avg_dot_pct_3y": "3Y Avg Dot %",
    "career_avg_wkts_prev": "Career Avg Wkts",
    "seasons_played_prev": "Seasons Played",
    "wkts_trend": "Wickets Trend (3Y)",
    "env_avg_wkts_match": "Era Wkts/Match",
    "env_league_econ": "League Econ Era",
    "env_league_sr": "League SR Era",
    "env_avg_runs_match": "Era Runs/Match",
}


def _save(fig: plt.Figure, filename: str) -> None:
    out = config.CHARTS_DIR / filename
    fig.savefig(out, dpi=260, bbox_inches="tight", facecolor=config.WHITE, pad_inches=0.14)
    plt.close(fig)
    print(f"[Charts] Saved {filename}")


def _short_name(name: str, max_len: int = 16) -> str:
    if len(name) <= max_len:
        return name
    parts = name.split()
    if len(parts) >= 2:
        return f"{parts[0][0]} {' '.join(parts[1:])}"[:max_len]
    return name[:max_len]


def chart_01_purple_cap_winners(pc: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 4.3))
    x = np.arange(len(pc))
    w = 0.39
    avg_w = pc["wickets"].mean()

    ax.bar(x - w / 2, pc["wickets"], width=w, color=config.PURPLE_PRIMARY, label="Purple Cap Winner (#1)", zorder=3)
    ax.bar(x + w / 2, pc["runner_up_wickets"], width=w, color=config.NAVY_LIGHT, alpha=0.88, label="Runner-Up (#2)", zorder=3)
    ax.axhline(avg_w, color=config.TEAL_ACCENT, linestyle="--", linewidth=1.3, label=f"Historical Avg Winning Wickets ({avg_w:.1f})", zorder=4)

    for i, r in pc.iterrows():
        lbl = _short_name(str(r["bowler"]), 12)
        ax.text(
            x[i] - w / 2,
            r["wickets"] + 0.55,
            f"{int(r['wickets'])}\n{lbl}",
            ha="center",
            va="bottom",
            fontsize=5.7,
            color=config.NAVY_DARK,
            fontweight="bold",
            linespacing=1.05,
            bbox=dict(facecolor=config.WHITE, edgecolor="none", pad=0.45, alpha=0.88),
            zorder=5,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([str(int(y)) for y in pc["year"]], fontsize=8.0)
    ax.set_ylabel("Total Wickets in Season")
    ax.set_xlabel("IPL Season")
    ax.set_ylim(0, pc["wickets"].max() + 10.2)
    ax.set_title("Season-wise IPL Purple Cap Winning Wickets vs Runner-Up (2008–2026)", pad=10)
    ax.grid(axis="y", alpha=0.6, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", ncol=3, fontsize=7.4, frameon=True, facecolor=config.WHITE, edgecolor=config.BORDER_LIGHT)
    fig.text(
        0.5, -0.02,
        f"Cricket Insight: Purple Cap winners average {avg_w:.1f} wickets/season (range {int(pc['wickets'].min())}–{int(pc['wickets'].max())}); "
        f"official tie-breaker uses lower economy rate.",
        ha="center", fontsize=7.6, style="italic", color=config.SLATE_LIGHT,
    )
    _save(fig, "01_historical_purple_cap_winners.png")


def chart_02_bowling_evolution(season_df: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.0))
    yrs = season_df["year"].values

    # Panel 1: Economy Rate & Runs/Match inflation
    ax1.axvspan(2022.5, 2026.5, color=config.PURPLE_SOFT, alpha=0.75, label="Impact Player Era (2023–26)", zorder=0)
    ax1.plot(yrs, season_df["env_league_econ"], color=config.PURPLE_PRIMARY, marker="o", markersize=4.5, linewidth=2.1, label="League Economy (Runs/Over)", zorder=3)
    ax1.set_title("Economy Rate Inflation (2008–2026)")
    ax1.set_xlabel("Season")
    ax1.set_ylabel("Runs Conceded per Over")
    ax1.grid(axis="y", alpha=0.6)
    ax1.set_xticks(range(2008, 2027, 2))
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1_r = ax1.twinx()
    ax1_r.plot(yrs, season_df["env_avg_runs_match"], color=config.AMBER_ACCENT, linestyle="--", marker="s", markersize=3.2, linewidth=1.35, alpha=0.85, label="Avg Runs/Match (Both Teams)")
    ax1_r.set_ylabel("Avg Runs / Match", color=config.AMBER_ACCENT, fontsize=8.4)
    ax1_r.tick_params(axis="y", labelcolor=config.AMBER_ACCENT, labelsize=7.8)
    ax1_r.spines["top"].set_visible(False)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.0, frameon=True, facecolor=config.WHITE, edgecolor=config.BORDER_LIGHT)

    # Panel 2: Strike Rate & Dot Ball %
    ax2.axvspan(2022.5, 2026.5, color=config.PURPLE_SOFT, alpha=0.75, zorder=0)
    l_sr = ax2.plot(yrs, season_df["env_league_sr"], color=config.NAVY_DARK, marker="o", markersize=4.3, linewidth=2.0, label="League Bowling Strike Rate (Balls/Wkt)")
    ax2.set_title("Bowling Strike Rate & Dot Ball %")
    ax2.set_xlabel("Season")
    ax2.set_ylabel("Balls per Wicket (Lower = Sharper)")
    ax2.grid(axis="y", alpha=0.6)
    ax2.set_xticks(range(2008, 2027, 2))
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2_r = ax2.twinx()
    l_dot = ax2_r.plot(yrs, season_df["env_league_dot_pct"], color=config.TEAL_ACCENT, linestyle="--", marker="^", markersize=3.6, linewidth=1.6, label="Dot Ball %")
    ax2_r.set_ylabel("Dot Ball %", color=config.TEAL_ACCENT, fontsize=8.4)
    ax2_r.tick_params(axis="y", labelcolor=config.TEAL_ACCENT, labelsize=7.8)
    ax2_r.spines["top"].set_visible(False)
    ax2.legend(l_sr + l_dot, [h.get_label() for h in l_sr + l_dot], loc="lower left", fontsize=7.0, frameon=True, facecolor=config.WHITE, edgecolor=config.BORDER_LIGHT)

    plt.tight_layout(w_pad=2.4)
    fig.text(
        0.5, -0.03,
        "Cricket Insight: League economy surged sharply in 2023–2026 while dot-ball % fell — explaining why the ML model adjusts for bowling era.",
        ha="center", fontsize=7.6, style="italic", color=config.SLATE_LIGHT,
    )
    _save(fig, "02_season_wicket_trends.png")


def chart_03_top10_all_time(career: pd.DataFrame) -> None:
    top10 = career.head(10).iloc[::-1].copy()
    fig, ax = plt.subplots(figsize=(9.8, 4.1))
    colors = [config.PURPLE_PRIMARY if r["purple_caps"] > 0 else config.NAVY for _, r in top10.iterrows()]
    bars = ax.barh(top10["bowler"], top10["wickets"], color=colors, height=0.66, zorder=3)

    for bar, (_, r) in zip(bars, top10.iterrows()):
        cap_txt = f"  ★ {int(r['purple_caps'])}x PC" if r["purple_caps"] > 0 else ""
        ax.text(
            bar.get_width() + 2.5,
            bar.get_y() + bar.get_height() / 2,
            f"{int(r['wickets'])} wkts  (Econ {r['econ']:.2f}, SR {r['bowl_sr']:.1f}){cap_txt}",
            va="center", ha="left", fontsize=7.6, color=config.NAVY_DARK, fontweight="bold",
        )

    ax.set_xlim(0, top10["wickets"].max() + 92)
    ax.set_xlabel("Career IPL Wickets (Super Overs Excluded)")
    ax.set_title("Top 10 All-Time IPL Wicket-Takers (2008–2026)", pad=10)
    ax.grid(axis="x", alpha=0.6, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    p1 = mpatches.Patch(color=config.PURPLE_PRIMARY, label="Won ≥1 Purple Cap")
    p2 = mpatches.Patch(color=config.NAVY, label="0 Purple Caps")
    ax.legend(handles=[p1, p2], loc="lower right", frameon=True, facecolor=config.WHITE, edgecolor=config.BORDER_LIGHT)
    _save(fig, "03_top10_all_time_wicket_takers.png")


def chart_04_winners_vs_contenders(sep_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.4))
    labels = ["Purple Cap\n(#1)", "Contenders\n(#2–#10)", "Other Regulars\n(#11+, ≥6 inn)"]
    bar_colors = [config.PURPLE_PRIMARY, config.NAVY, config.TEAL_ACCENT]

    metrics = [
        ("avg_innings", "Innings Bowled", "{:.1f}"),
        ("avg_wkts_per_inn", "Wickets per Innings", "{:.2f}"),
        ("avg_overs", "Overs Bowled / Season", "{:.1f}"),
        ("avg_econ", "Economy Rate (Runs/Over)", "{:.2f}"),
        ("avg_bowl_sr", "Bowling Strike Rate (Balls/Wkt)", "{:.1f}"),
        ("avg_top_inn_wkt_share_pct", "Top Spell Share of Total Wkts (%)", "{:.1f}%"),
    ]

    for ax, (col, title, fmt) in zip(axes.flat, metrics):
        vals = sep_df[col].values
        bars = ax.bar(labels, vals, color=bar_colors, width=0.58, zorder=3)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + (vals.max() * 0.025), fmt.format(v),
                    ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=config.NAVY_DARK)
        ax.set_title(title, fontsize=9.2, pad=7)
        ax.set_ylim(0, vals.max() * 1.22)
        ax.tick_params(axis="x", labelsize=7.0)
        ax.grid(axis="y", alpha=0.55, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle("What Separates Purple Cap Winners from Other Top Bowlers? (2008–2026 Averages)",
                 fontsize=11.5, fontweight="bold", color=config.NAVY_DARK, y=1.01)
    plt.tight_layout(h_pad=1.6, w_pad=1.6)
    fig.text(
        0.5, -0.02,
        "Cricket Insight: Winners bowl similar innings to #2–#10 contenders, but strike much faster, take more wickets/innings, and rely less on one spike spell.",
        ha="center", fontsize=7.5, style="italic", color=config.SLATE_LIGHT,
    )
    _save(fig, "04_winners_vs_contenders.png")


def chart_05_phase_analysis(phase_overall: pd.DataFrame, phase_season: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.9))
    phases = phase_overall["phase"].tolist()
    p_colors = [config.TEAL_ACCENT, config.NAVY, config.PURPLE_PRIMARY]

    x = np.arange(len(phases))
    w = 0.36
    b1 = ax1.bar(x - w / 2, phase_overall["wickets"], width=w, color=p_colors, zorder=3, label="Total Wickets")
    for bar, v, econ, sr in zip(b1, phase_overall["wickets"], phase_overall["econ"], phase_overall["bowl_sr"]):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 120, f"{int(v):,}\n(SR {sr:.1f})",
                 ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=config.NAVY_DARK)
    ax1.set_xticks(x)
    ax1.set_xticklabels(phases, fontsize=8.0)
    ax1.set_ylabel("Total Bowler Wickets (2008–2026)")
    ax1.set_ylim(0, phase_overall["wickets"].max() * 1.24)
    ax1.set_title("Wickets & Strike Rate by Match Phase")
    ax1.grid(axis="y", alpha=0.55, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax1_r = ax1.twinx()
    ax1_r.plot(x + w / 2, phase_overall["econ"], color=config.AMBER_ACCENT, marker="D", markersize=6.5, linewidth=1.8, linestyle="--", label="Economy Rate")
    for xi, e in zip(x + w / 2, phase_overall["econ"]):
        ax1_r.text(xi, e + 0.18, f"{e:.2f}", ha="center", va="bottom", fontsize=7.0, color=config.AMBER_ACCENT, fontweight="bold")
    ax1_r.set_ylabel("Economy Rate (Runs/Over)", color=config.AMBER_ACCENT, fontsize=8.2)
    ax1_r.set_ylim(6.0, 11.4)
    ax1_r.tick_params(axis="y", labelcolor=config.AMBER_ACCENT)
    ax1_r.spines["top"].set_visible(False)

    # Panel 2: Season-wise economy by phase
    style_map = {
        "Powerplay (1-6)": (config.TEAL_ACCENT, "o"),
        "Middle (7-15)": (config.NAVY, "s"),
        "Death (16-20)": (config.PURPLE_PRIMARY, "^"),
    }
    ax2.axvspan(2022.5, 2026.5, color=config.PURPLE_SOFT, alpha=0.7, zorder=0)
    for ph in phases:
        sub = phase_season[phase_season["phase"] == ph].sort_values("year")
        c, m = style_map[ph]
        ax2.plot(sub["year"], sub["econ"], label=ph, color=c, marker=m, markersize=3.8, linewidth=1.85)
    ax2.set_title("Economy Rate by Phase Across Seasons (2008–2026)")
    ax2.set_xlabel("Season")
    ax2.set_ylabel("Runs Conceded per Over")
    ax2.set_xticks(range(2008, 2027, 2))
    ax2.grid(axis="y", alpha=0.55)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", fontsize=7.2, frameon=True, facecolor=config.WHITE, edgecolor=config.BORDER_LIGHT)

    plt.tight_layout(w_pad=2.4)
    _save(fig, "05_bowling_phase_analysis.png")


def chart_06_recent_form(rec_matrix: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.7, 4.3), gridspec_kw={"width_ratios": [1.15, 1.0]})
    yrs = [int(c) for c in rec_matrix.columns]
    cmap_lines = sns.color_palette("tab10", len(rec_matrix))

    for i, (bowler, row) in enumerate(rec_matrix.iterrows()):
        vals = row.values.astype(float)
        lw = 2.4 if i < 3 or bowler == rec_matrix.index[-1] else 1.35
        alpha = 0.95 if i < 5 or bowler == rec_matrix.index[-1] else 0.72
        ax1.plot(yrs, vals, marker="o", markersize=4.2, linewidth=lw, alpha=alpha, color=cmap_lines[i], label=_short_name(bowler, 15))
    ax1.set_title("5-Season Wicket Trajectories (2022–2026)")
    ax1.set_xlabel("Season")
    ax1.set_ylabel("Total Wickets in Season")
    ax1.set_xticks(yrs)
    ax1.grid(axis="y", alpha=0.55)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=6.8, frameon=True, facecolor=config.WHITE, edgecolor=config.BORDER_LIGHT)

    # Heatmap
    mat_vals = rec_matrix.copy()
    mat_vals.index = [_short_name(b, 15) for b in mat_vals.index]
    mat_vals.columns = [str(int(c)) for c in mat_vals.columns]
    sns.heatmap(
        mat_vals,
        annot=True,
        fmt=".0f",
        cmap=sns.light_palette(config.PURPLE_PRIMARY, as_cmap=True),
        linewidths=0.6,
        linecolor=config.WHITE,
        cbar_kws={"label": "Season Wickets", "shrink": 0.85},
        annot_kws={"size": 7.6, "weight": "bold"},
        ax=ax2,
    )
    ax2.set_title("Wickets Matrix (2022–2026)")
    ax2.set_xlabel("Season")
    ax2.set_ylabel("")
    ax2.tick_params(axis="y", rotation=0, labelsize=7.4)

    plt.tight_layout(w_pad=3.2)
    fig.text(
        0.5, -0.02,
        "Analytical Question: Which bowlers show sustained multi-season wicket volume versus sudden single-year spikes?",
        ha="center", fontsize=7.5, style="italic", color=config.SLATE_LIGHT,
    )
    _save(fig, "06_recent_form_trends_2022_2026.png")


def chart_07_correlations(train_df: pd.DataFrame, corr_df: pd.DataFrame, selected_feats: list[str]) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.9, 4.6), gridspec_kw={"width_ratios": [1.18, 1.0]})

    hm_cols = ["target_wickets"] + [
        "prev_wickets", "recent_avg_wkts_3y", "recent_avg_wkts_2y", "career_avg_wkts_prev",
        "prev_innings", "prev_wkts_per_inn", "prev_balls_per_inn", "prev_econ",
        "prev_bowl_sr", "prev_dot_pct", "prev_maidens", "prev_death_share",
        "prev_pp_share", "wkts_trend", "env_league_econ",
    ]
    hm_cols = [c for c in hm_cols if c in train_df.columns]
    labels = ["Target Wkts (T)" if c == "target_wickets" else SHORT_FEAT_LABELS.get(c, c).replace("Last Season ", "Prev ") for c in hm_cols]
    cmat = train_df[hm_cols].corr()
    cmat.index = labels
    cmat.columns = labels

    sns.heatmap(
        cmat,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        center=0,
        linewidths=0.35,
        annot_kws={"size": 5.3},
        cbar_kws={"shrink": 0.78},
        ax=ax1,
    )
    ax1.set_title("Historical Feature Correlation Matrix (Zero Leakage)", fontsize=9.8, pad=8)
    ax1.tick_params(axis="x", rotation=42, labelsize=6.5)
    ax1.tick_params(axis="y", rotation=0, labelsize=6.5)

    # Predictive strength bar chart
    top_corr = corr_df.head(18).iloc[::-1].copy()
    bar_colors = [config.PURPLE_PRIMARY if f in selected_feats else config.NAVY_LIGHT for f in top_corr["feature"]]
    y_lbls = [SHORT_FEAT_LABELS.get(f, f) for f in top_corr["feature"]]
    bars = ax2.barh(y_lbls, top_corr["pearson_r"], color=bar_colors, height=0.68, zorder=3)
    ax2.axvline(0, color=config.SLATE_DARK, linewidth=0.8)
    for bar, r in zip(bars, top_corr["pearson_r"]):
        dx = 0.015 if r >= 0 else -0.015
        ha = "left" if r >= 0 else "right"
        ax2.text(r + dx, bar.get_y() + bar.get_height() / 2, f"{r:+.2f}", va="center", ha=ha, fontsize=6.6, color=config.NAVY_DARK, fontweight="bold")
    ax2.set_xlim(-0.55, 0.72)
    ax2.set_xlabel("Pearson Correlation (r) with Next-Season Wickets")
    ax2.set_title("Predictive Strength of Pre-Season Factors\n(Purple = Selected Model Features)", fontsize=9.6, pad=8)
    ax2.tick_params(axis="y", labelsize=6.9)
    ax2.grid(axis="x", alpha=0.55, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout(w_pad=2.4)
    _save(fig, "07_feature_correlations.png")


def chart_08_actual_vs_pred(oof: pd.DataFrame, season_df: pd.DataFrame, val_sum: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1))
    best_name = val_sum["best_model_name"]
    mae = val_sum["full_metrics"]["mae"]
    rmse = val_sum["full_metrics"]["rmse"]
    r2 = val_sum["full_metrics"]["r2"]

    ax1.scatter(oof["target_wickets"], oof["predicted_wickets"], s=16, alpha=0.45, color=config.NAVY_LIGHT, edgecolors="none", label="Bowler-Seasons (2019–2026)")

    # Highlight actual Purple Cap winners present in OOF
    pc_pts = []
    for _, sr in season_df.iterrows():
        y = int(sr["test_year"])
        w = sr["official_pc_winner"]
        m = oof[(oof["target_year"] == y) & (oof["bowler"] == w)]
        if not m.empty:
            pc_pts.append((float(m["target_wickets"].iloc[0]), float(m["predicted_wickets"].iloc[0]), f"{_short_name(w, 10)} '{str(y)[-2:]}"))
    if pc_pts:
        px, py, pl = zip(*pc_pts)
        ax1.scatter(px, py, s=55, color=config.PURPLE_PRIMARY, edgecolors=config.WHITE, linewidths=0.8, zorder=5, label="Actual Purple Cap Winner")
        offsets = [(-22, -13), (6, 8), (0, -14), (-14, 10), (0, 9), (-22, 8), (8, -12), (0, 9)]
        for idx_p, (x_i, y_i, lbl) in enumerate(pc_pts):
            dx, dy = offsets[idx_p % len(offsets)]
            ax1.annotate(
                lbl, (x_i, y_i), textcoords="offset points", xytext=(dx, dy),
                ha="center", fontsize=5.9, fontweight="bold", color=config.PURPLE_DEEP,
                bbox=dict(facecolor=config.WHITE, edgecolor="none", pad=0.35, alpha=0.85),
            )

    max_v = max(oof["target_wickets"].max(), oof["predicted_wickets"].max()) + 2
    ax1.plot([0, max_v], [0, max_v], color=config.TEAL_ACCENT, linestyle="--", linewidth=1.3, label="Perfect Prediction (y = x)")
    ax1.set_xlim(0, max_v)
    ax1.set_ylim(0, max_v * 0.88)
    ax1.set_xlabel("Actual Seasonal Wickets")
    ax1.set_ylabel("Predicted Seasonal Wickets (Out-of-Sample)")
    ax1.set_title(f"Walk-Forward Actual vs Predicted (2019–2026)\n{best_name}: MAE={mae:.2f} | RMSE={rmse:.2f} | R²={r2:.3f}", fontsize=9.8)
    ax1.grid(alpha=0.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", fontsize=7.0, frameon=True, facecolor=config.WHITE, edgecolor=config.BORDER_LIGHT)

    # Panel 2: Residuals distribution
    res = oof["residual"].values
    mean_res = float(np.mean(res))
    ax2.hist(res, bins=26, color=config.PURPLE_BRIGHT, alpha=0.82, edgecolor=config.WHITE, density=False, zorder=3)
    sns.kdeplot(res, ax=ax2, color=config.NAVY_DARK, linewidth=1.6, label=None, visible=False)
    ax2.axvline(0, color=config.NAVY_DARK, linestyle="--", linewidth=1.3, label="Zero Error")
    ax2.axvline(mean_res, color=config.TEAL_ACCENT, linestyle=":", linewidth=1.5, label=f"Mean Residual ({mean_res:+.2f})")
    ax2.set_xlabel("Residual (Actual Wickets − Predicted Wickets)")
    ax2.set_ylabel("Count of Bowler-Seasons")
    ax2.set_title("Distribution of Prediction Errors (2019–2026)", fontsize=9.8)
    ax2.grid(axis="y", alpha=0.55, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", fontsize=7.4, frameon=True, facecolor=config.WHITE, edgecolor=config.BORDER_LIGHT)

    plt.tight_layout(w_pad=2.3)
    fig.text(
        0.5, -0.02,
        "Cricket Insight: Out-of-sample residuals center near zero, while regression pulls extreme 24–29 wicket outlier spikes slightly toward average.",
        ha="center", fontsize=7.4, style="italic", color=config.SLATE_LIGHT,
    )
    _save(fig, "08_actual_vs_predicted_and_residuals.png")


def chart_09_walk_forward_and_backtest(season_df: pd.DataFrame, bt26: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.7, 4.1), gridspec_kw={"width_ratios": [1.05, 1.05]})
    yrs = season_df["test_year"].values
    x = np.arange(len(yrs))
    w = 0.36

    b1 = ax1.bar(x - w / 2, season_df["mae"], width=w, color=config.TEAL_ACCENT, label="MAE (Wickets)", zorder=3)
    b2 = ax1.bar(x + w / 2, season_df["rmse"], width=w, color=config.NAVY, label="RMSE (Wickets)", zorder=3)
    for bar, v in zip(b1, season_df["mae"]):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.14, f"{v:.1f}", ha="center", va="bottom", fontsize=6.4, color=config.NAVY_DARK, fontweight="bold")
    for bar, v in zip(b2, season_df["rmse"]):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.14, f"{v:.1f}", ha="center", va="bottom", fontsize=6.4, color=config.NAVY_DARK, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{int(y)}\n({int(ov)}/10)" for y, ov in zip(yrs, season_df["top10_overlap"])], fontsize=7.1)
    ax1.set_ylabel("Error in Seasonal Wickets")
    ax1.set_xlabel("Test Season (Top-10 Overlap)")
    ax1.set_ylim(0, season_df["rmse"].max() * 1.32)
    ax1.set_title("Season-by-Season Walk-Forward Performance", fontsize=9.8)
    ax1.grid(axis="y", alpha=0.55, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax1_r = ax1.twinx()
    ax1_r.plot(x, season_df["r2"], color=config.PURPLE_PRIMARY, marker="o", markersize=5.2, linewidth=1.9, label="R² Score")
    ax1_r.set_ylabel("R² Score", color=config.PURPLE_PRIMARY, fontsize=8.3)
    ax1_r.set_ylim(0, 0.72)
    ax1_r.tick_params(axis="y", labelcolor=config.PURPLE_PRIMARY)
    ax1_r.spines["top"].set_visible(False)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=6.9, frameon=True, facecolor=config.WHITE, edgecolor=config.BORDER_LIGHT)

    # Panel 2: 2026 Backtest Top 10 Predicted vs Actual
    bt = bt26.iloc[::-1].copy()
    yb = np.arange(len(bt))
    hb = 0.37
    ax2.barh(yb - hb / 2, bt["predicted_wickets"], height=hb, color=config.PURPLE_PRIMARY, label="Predicted 2026 (using ≤2025 data)", zorder=3)
    ax2.barh(yb + hb / 2, bt["target_wickets"], height=hb, color=config.NAVY, label="Actual 2026 Wickets", zorder=3)
    for i, (_, r) in enumerate(bt.iterrows()):
        ax2.text(r["predicted_wickets"] + 0.3, yb[i] - hb / 2, f"{r['predicted_wickets']:.1f}", va="center", fontsize=6.2, color=config.PURPLE_DEEP, fontweight="bold")
        ax2.text(r["target_wickets"] + 0.3, yb[i] + hb / 2, f"{int(r['target_wickets'])}", va="center", fontsize=6.2, color=config.NAVY_DARK, fontweight="bold")
    ax2.set_yticks(yb)
    ax2.set_yticklabels([_short_name(b, 19) for b in bt["bowler"]], fontsize=7.3)
    ax2.set_xlabel("Seasonal Wickets")
    ax2.set_xlim(0, max(bt["target_wickets"].max(), bt["predicted_wickets"].max()) + 4.8)
    ax2.set_title("Blind Backtest: 2026 Predicted Top 10 vs Actual", fontsize=9.8)
    ax2.grid(axis="x", alpha=0.55, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower right", fontsize=6.9, frameon=True, facecolor=config.WHITE, edgecolor=config.BORDER_LIGHT)

    plt.tight_layout(w_pad=2.5)
    _save(fig, "09_walk_forward_and_2026_backtest.png")


def chart_10_top10_2027_predictions(top10: pd.DataFrame, val_sum: dict) -> None:
    fig, ax = plt.subplots(figsize=(10.2, 4.35))
    df_p = top10.iloc[::-1].copy()
    rmse = val_sum["full_metrics"]["rmse"]
    best_name = val_sum["best_model_name"]

    labels = [f"#{int(r['rank_2027'])}  {r['bowler']} ({r['team_2027_abbr']})" for _, r in df_p.iterrows()]
    vals = df_p["predicted_wickets"].values
    colors = [config.PURPLE_PRIMARY if int(r["rank_2027"]) == 1 else config.NAVY for _, r in df_p.iterrows()]

    bars = ax.barh(labels, vals, color=colors, height=0.56, zorder=3)
    # Realistic ±1 Historical RMSE error bars
    xerr_low = np.minimum(vals, rmse)
    xerr_high = np.full_like(vals, rmse)
    ax.errorbar(
        vals, np.arange(len(vals)), xerr=[xerr_low, xerr_high],
        fmt="none", ecolor="#64748B", elinewidth=1.05, capsize=3.5, capthick=1.0,
        label=f"±1 Historical RMSE (±{rmse:.1f} wickets)", zorder=4,
    )

    for bar, v in zip(bars, vals):
        ax.text(v + 0.25, bar.get_y() + bar.get_height() + 0.04, f"{v:.1f} wkts",
                ha="left", va="bottom", fontsize=7.2, fontweight="bold", color=config.NAVY_DARK)

    ax.set_xlim(0, vals.max() + rmse + 3.2)
    ax.set_xlabel("Predicted Total Wickets in IPL 2027")
    ax.set_title(f"IPL 2027 Purple Cap Predictions: Top 10 Contenders ({best_name})", pad=10)
    ax.grid(axis="x", alpha=0.55, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True, facecolor=config.WHITE, edgecolor=config.BORDER_LIGHT)
    fig.text(
        0.5, -0.02,
        f"Note: Forecasts use strictly pre-2027 bowling statistics (≤2026). Uncertainty bars reflect historical walk-forward RMSE (±{rmse:.1f} wkts).",
        ha="center", fontsize=7.4, style="italic", color=config.SLATE_LIGHT,
    )
    _save(fig, "10_ipl_2027_top10_predictions.png")


def chart_11_factor_contributions(contrib_df: pd.DataFrame, top10: pd.DataFrame, meta: dict) -> None:
    df_c = contrib_df.head(10).iloc[::-1].copy()
    feats = meta["selected_features"]
    base_mean = meta["train_target_mean"]
    feat_cols = [f"contrib_{f}" for f in feats]
    palette = [
        "#2563EB",  # blue
        "#D97706",  # amber
        "#0D9488",  # teal
        "#DC2626",  # red
        "#6D28D9",  # purple
        "#7C2D12",  # brown
        "#EC4899",  # pink
        "#475569",  # slate
    ]

    fig, ax = plt.subplots(figsize=(10.3, 4.4))
    y = np.arange(len(df_c))
    pos_left = np.zeros(len(df_c))
    neg_left = np.zeros(len(df_c))

    for i, (f, col) in enumerate(zip(feats, feat_cols)):
        vals = df_c[col].values
        pos = np.where(vals > 0, vals, 0.0)
        neg = np.where(vals < 0, vals, 0.0)
        lbl = SHORT_FEAT_LABELS.get(f, f)
        color = palette[i % len(palette)]
        ax.barh(y, pos, left=pos_left, height=0.62, color=color, edgecolor=config.WHITE, linewidth=0.5, label=lbl, zorder=3)
        ax.barh(y, neg, left=neg_left, height=0.62, color=color, edgecolor=config.WHITE, linewidth=0.5, zorder=3)
        pos_left += pos
        neg_left += neg

    ax.axvline(0, color=config.SLATE_DARK, linewidth=0.9, zorder=4)
    labels = [f"#{int(r['rank_2027'])}  {r['bowler']} ({r['predicted_wickets']:.1f})" for _, r in df_c.iterrows()]
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7.6)
    ax.set_xlabel("Wicket Contribution Relative to Historical Average Eligible Bowler")
    ax.set_title("Why the Model Favours Each Top 10 Contender (Linear Factor Contributions)", pad=10)
    ax.grid(axis="x", alpha=0.55, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=7.1, frameon=True, facecolor=config.WHITE, edgecolor=config.BORDER_LIGHT)
    fig.text(
        0.5, -0.02,
        f"Base average eligible bowler: {base_mean:.1f} wickets/season. Bars show exact linear shift above (+) or below (−) average.",
        ha="center", fontsize=7.4, style="italic", color=config.SLATE_LIGHT,
    )
    _save(fig, "11_feature_importance_and_contributions.png")


def chart_12_model_comparison_and_importance(model_comp: pd.DataFrame, imp_df: pd.DataFrame, val_sum: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.7, 4.0), gridspec_kw={"width_ratios": [1.18, 1.0]})

    mc = model_comp.sort_values("full_rmse", ascending=True).copy()
    ym = np.arange(len(mc))
    h = 0.36
    best_name = val_sum["best_model_name"]

    c_rmse = [config.PURPLE_PRIMARY if m == best_name else config.NAVY for m in mc["model"]]
    ax1.barh(ym - h / 2, mc["full_rmse"], height=h, color=c_rmse, label="RMSE (2019–26)", zorder=3)
    ax1.barh(ym + h / 2, mc["full_mae"], height=h, color=config.TEAL_ACCENT, alpha=0.88, label="MAE (2019–26)", zorder=3)
    for i, (_, r) in enumerate(mc.iterrows()):
        ax1.text(r["full_rmse"] + 0.06, ym[i] - h / 2, f"{r['full_rmse']:.2f}", va="center", fontsize=6.7, fontweight="bold", color=config.NAVY_DARK)
        ax1.text(r["full_mae"] + 0.06, ym[i] + h / 2, f"{r['full_mae']:.2f}", va="center", fontsize=6.7, color=config.TEAL_ACCENT)

    ax1.set_yticks(ym)
    ax1.set_yticklabels(mc["model"], fontsize=7.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("Out-of-Sample Error (Wickets — Lower is Better)")
    ax1.set_xlim(0, mc["full_rmse"].max() + 1.05)
    ax1.set_title("Model Comparison (Walk-Forward 2019–2026)", fontsize=9.8)
    ax1.grid(axis="x", alpha=0.55, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=7.1, frameon=True, facecolor=config.WHITE, edgecolor=config.BORDER_LIGHT)

    # Panel 2: Permutation Feature Importance
    imp = imp_df.sort_values("perm_importance_rmse", ascending=True).copy()
    yi = np.arange(len(imp))
    imp_lbls = [SHORT_FEAT_LABELS.get(f, f) for f in imp["feature"]]
    ax2.barh(yi, imp["perm_importance_rmse"], xerr=imp["perm_importance_std"], height=0.60,
             color=config.PURPLE_BRIGHT, ecolor=config.NAVY_DARK, capsize=3, zorder=3)
    for i, v in enumerate(imp["perm_importance_rmse"]):
        v_disp = 0.0 if abs(v) < 0.005 else v
        ax2.text(max(v, 0) + imp["perm_importance_std"].max() + 0.04, yi[i], f"{v_disp:.2f}", va="center", fontsize=7.0, fontweight="bold", color=config.NAVY_DARK)
    ax2.set_yticks(yi)
    ax2.set_yticklabels(imp_lbls, fontsize=7.4)
    ax2.set_xlabel("RMSE Increase When Shuffled (Wickets)")
    ax2.set_xlim(0, (imp["perm_importance_rmse"] + imp["perm_importance_std"]).max() * 1.24)
    ax2.set_title(f"Permutation Feature Importance ({best_name})", fontsize=9.8)
    ax2.grid(axis="x", alpha=0.55, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout(w_pad=2.5)
    _save(fig, "12_model_comparison_and_importance.png")


def generate_all_charts() -> None:
    """Load processed tables and render all 12 report charts."""
    pc = pd.read_csv(config.TABLES_DIR / "02_purple_cap_winners.csv")
    season_df = pd.read_csv(config.TABLES_DIR / "02_season_trends.csv")
    career = pd.read_csv(config.TABLES_DIR / "02_all_time_wicket_takers.csv")
    sep_df = pd.read_csv(config.TABLES_DIR / "02_winners_vs_contenders.csv")
    phase_overall = pd.read_csv(config.TABLES_DIR / "02_phase_overall.csv")
    phase_season = pd.read_csv(config.TABLES_DIR / "02_phase_season.csv")
    rec_matrix = pd.read_csv(config.TABLES_DIR / "02_recent_wickets_matrix.csv", index_col=0)
    train_df = pd.read_csv(config.DATA_PROCESSED_DIR / "ml_training_dataset.csv")
    corr_df = pd.read_csv(config.TABLES_DIR / "03_feature_correlations.csv")
    oof = pd.read_csv(config.TABLES_DIR / "04_best_model_oof_predictions.csv")
    val_season = pd.read_csv(config.TABLES_DIR / "04_best_model_season_by_season.csv")
    bt26 = pd.read_csv(config.TABLES_DIR / "04_backtest_2026_top10.csv")
    model_comp = pd.read_csv(config.TABLES_DIR / "04_model_comparison.csv")
    imp_df = pd.read_csv(config.TABLES_DIR / "05_feature_importance.csv")
    top10 = pd.read_csv(config.PREDICTIONS_DIR / "ipl_2027_top10_predictions.csv")
    contrib_df = pd.read_csv(config.PREDICTIONS_DIR / "ipl_2027_factor_contributions.csv")

    with open(config.TABLES_DIR / "04_validation_summary.json", encoding="utf-8") as f:
        val_sum = json.load(f)
    with open(config.MODELS_DIR / "model_metadata.json", encoding="utf-8") as f:
        meta = json.load(f)

    chart_01_purple_cap_winners(pc)
    chart_02_bowling_evolution(season_df)
    chart_03_top10_all_time(career)
    chart_04_winners_vs_contenders(sep_df)
    chart_05_phase_analysis(phase_overall, phase_season)
    chart_06_recent_form(rec_matrix)
    chart_07_correlations(train_df, corr_df, val_sum["selected_features"])
    chart_08_actual_vs_pred(oof, val_season, val_sum)
    chart_09_walk_forward_and_backtest(val_season, bt26)
    chart_10_top10_2027_predictions(top10, val_sum)
    chart_11_factor_contributions(contrib_df, top10, meta)
    chart_12_model_comparison_and_importance(model_comp, imp_df, val_sum)


if __name__ == "__main__":
    generate_all_charts()
