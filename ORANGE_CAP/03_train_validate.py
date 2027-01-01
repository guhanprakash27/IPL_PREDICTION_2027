"""Stages 4–6: Feature Engineering (Zero Leakage), Multicollinearity/VIF, & Chronological MLR Validation.

Strictly enforces chronological, zero-leakage modelling:
- Every feature predicting season T is computed exclusively from seasons <= T-1.
- Never filters validation/test players using future (target-season) innings counts.
- Compares candidate feature sets AND training-recency strategies on expanding-window
  walk-forward validation (2022–2026) and a fixed holdout split (Train 2009–2022, Test 2023–2026).

Produces:
- Tables in outputs/tables/:
    * lag_features_history.csv
    * feature_correlations_vif.csv
    * model_comparison_walkforward.csv
    * test_2023_2026_predictions.csv
    * walkforward_by_season.csv
    * selected_model_coefficients.csv
- Charts in outputs/charts/:
    * 06_feature_correlations.png
    * 07_actual_vs_predicted.png
    * 08_walkforward_top10_validation.png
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
from scipy.stats import spearmanr
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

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
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.2,
        "font.size": 9.3,
    })


def build_feature_rows_for_target_season(
    ps: pd.DataFrame,
    env: pd.DataFrame,
    target_season: int,
    min_prev_innings: int = 3,
    require_target_match: bool = True,
) -> pd.DataFrame:
    """Build strictly pre-season features for target_season using ONLY seasons < target_season."""
    prev_season = target_season - 1
    hist = ps[ps["season"] < target_season].copy()
    prev = hist[hist["season"] == prev_season].copy()
    prev = prev[prev["innings"] >= min_prev_innings].copy()
    if prev.empty:
        return pd.DataFrame()

    # League scoring environment in T-1 (available before season T begins)
    env_prev_row = env[env["season"] == prev_season]
    env_avg_runs_match = float(env_prev_row["avg_runs_per_match"].iloc[0])
    env_league_sr = float(env_prev_row["league_sr"].iloc[0])

    # Pre-index history by batter for fast, transparent per-player aggregation
    hist_3y = hist[hist["season"] >= target_season - 3]
    hist_2y = hist[hist["season"] >= target_season - 2]
    prev2 = hist[hist["season"] == target_season - 2][["batter", "runs", "runs_per_inn"]].rename(
        columns={"runs": "prev2_runs", "runs_per_inn": "prev2_rpi"}
    )

    agg_3y = (
        hist_3y.groupby("batter", as_index=False)
        .agg(
            recent_avg_runs_3y=("runs", "mean"),
            recent_avg_inn_3y=("innings", "mean"),
            recent_avg_rpi_3y=("runs_per_inn", "mean"),
            recent_avg_sr_3y=("strike_rate", "mean"),
            recent_seasons_3y=("season", "nunique"),
        )
    )
    agg_2y = (
        hist_2y.groupby("batter", as_index=False)
        .agg(
            recent_avg_runs_2y=("runs", "mean"),
            recent_avg_inn_2y=("innings", "mean"),
            recent_avg_rpi_2y=("runs_per_inn", "mean"),
        )
    )
    agg_career = (
        hist.groupby("batter", as_index=False)
        .agg(
            career_avg_runs_prev=("runs", "mean"),
            career_avg_rpi_prev=("runs_per_inn", "mean"),
            career_total_runs_prev=("runs", "sum"),
            career_seasons_prev=("season", "nunique"),
        )
    )

    feat = prev[[
        "batter", "team", "season", "innings", "runs", "balls_faced", "runs_per_inn",
        "avg_balls_per_inn", "strike_rate", "boundary_pct", "dot_ball_pct",
        "fifty_plus_rate", "thirty_plus_rate", "avg_bat_pos", "pp_run_share",
        "inn_share_of_team", "cv_runs",
    ]].rename(columns={
        "season": "prev_season",
        "team": "prev_team",
        "innings": "prev_innings",
        "runs": "prev_runs",
        "balls_faced": "prev_balls_faced",
        "runs_per_inn": "prev_runs_per_inn",
        "avg_balls_per_inn": "prev_avg_balls",
        "strike_rate": "prev_strike_rate",
        "boundary_pct": "prev_boundary_pct",
        "dot_ball_pct": "prev_dot_pct",
        "fifty_plus_rate": "prev_fifty_plus_rate",
        "thirty_plus_rate": "prev_thirty_plus_rate",
        "avg_bat_pos": "prev_bat_pos",
        "pp_run_share": "prev_pp_share",
        "inn_share_of_team": "prev_inn_share",
        "cv_runs": "prev_cv_runs",
    })

    feat = feat.merge(agg_3y, on="batter", how="left")
    feat = feat.merge(agg_2y, on="batter", how="left")
    feat = feat.merge(agg_career, on="batter", how="left")
    feat = feat.merge(prev2, on="batter", how="left")

    # Form momentum: change from T-2 to T-1 (0 when player did not play T-2)
    feat["runs_trend"] = np.where(
        feat["prev2_runs"].notna(), feat["prev_runs"] - feat["prev2_runs"], 0.0
    )
    feat["played_prev2"] = feat["prev2_runs"].notna().astype(int)
    feat["env_avg_runs_match"] = env_avg_runs_match
    feat["env_league_sr"] = env_league_sr
    feat["target_season"] = target_season

    if require_target_match:
        tgt = ps[ps["season"] == target_season][["batter", "runs", "innings", "season_rank"]].rename(
            columns={
                "runs": "target_runs",
                "innings": "target_innings",
                "season_rank": "target_season_rank",
            }
        )
        feat = feat.merge(tgt, on="batter", how="inner")

    return feat


def build_all_lag_data(ps: pd.DataFrame, env: pd.DataFrame, start_season: int = 2009, end_season: int = 2026) -> pd.DataFrame:
    frames = []
    for s in range(start_season, end_season + 1):
        f = build_feature_rows_for_target_season(ps, env, s, min_prev_innings=3, require_target_match=True)
        if not f.empty:
            frames.append(f)
    return pd.concat(frames, ignore_index=True)


def compute_vif(df: pd.DataFrame, features: list[str]) -> pd.Series:
    """Calculate Variance Inflation Factor using sklearn LinearRegression."""
    X = df[features].dropna()
    vifs = {}
    for col in features:
        others = [c for c in features if c != col]
        if not others:
            vifs[col] = 1.0
            continue
        reg = LinearRegression().fit(X[others], X[col])
        r2 = reg.score(X[others], X[col])
        vifs[col] = float(1.0 / (1.0 - r2)) if r2 < 0.9999 else np.inf
    return pd.Series(vifs, name="VIF")


def eval_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": float(mse),
        "RMSE": float(np.sqrt(mse)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def evaluate_ranking_metrics(df_season: pd.DataFrame, pred_col: str = "pred_runs") -> dict:
    """Assess Orange Cap contender ranking quality within a single season."""
    y_true = df_season["target_runs"].values
    y_pred = df_season[pred_col].values
    rho, _ = spearmanr(y_true, y_pred)

    actual_top10 = set(df_season.nlargest(10, "target_runs")["batter"])
    pred_top10 = set(df_season.nlargest(10, pred_col)["batter"])
    overlap10 = len(actual_top10 & pred_top10)

    # Actual Orange Cap winner (among those eligible with prev_innings >= 3)
    actual_winner_row = df_season.loc[df_season["target_runs"].idxmax()]
    ranked = df_season.sort_values(pred_col, ascending=False).reset_index(drop=True)
    ranked["pred_rank"] = ranked.index + 1
    winner_pred_rank = int(ranked.loc[ranked["batter"] == actual_winner_row["batter"], "pred_rank"].iloc[0])

    # True season #1 (even if rookie with no prev season)
    true_oc = df_season[df_season["target_season_rank"] == 1]
    true_oc_name = true_oc["batter"].iloc[0] if not true_oc.empty else "(Not in prev season)"
    true_oc_pred_rank = (
        int(ranked.loc[ranked["batter"] == true_oc_name, "pred_rank"].iloc[0])
        if not true_oc.empty
        else None
    )

    return {
        "n_players": len(df_season),
        "spearman_rho": float(rho),
        "top10_overlap": overlap10,
        "eligible_top_scorer": actual_winner_row["batter"],
        "eligible_top_actual": float(actual_winner_row["target_runs"]),
        "eligible_top_pred_rank": winner_pred_rank,
        "true_orange_cap": true_oc_name,
        "true_oc_pred_rank": true_oc_pred_rank,
    }


def make_sample_weights(seasons: np.ndarray, mode: str, current_target: int) -> np.ndarray | None:
    if mode == "equal":
        return None
    age = current_target - seasons  # age=1 for most recent transition
    if mode == "exp_0.90":
        return np.power(0.90, age - 1)
    if mode == "exp_0.80":
        return np.power(0.80, age - 1)
    return None


def walkforward_eval(
    data: pd.DataFrame,
    features: list[str],
    test_seasons: list[int],
    weight_mode: str = "equal",
    min_train_season: int = 2009,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Expanding-window chronological walk-forward validation."""
    all_preds = []
    season_rows = []

    for ts in test_seasons:
        tr = data[(data["target_season"] >= min_train_season) & (data["target_season"] < ts)]
        te = data[data["target_season"] == ts].copy()
        w = make_sample_weights(tr["target_season"].values, weight_mode, ts)

        model = LinearRegression()
        model.fit(tr[features], tr["target_runs"], sample_weight=w)
        te["pred_runs"] = model.predict(te[features])
        te["residual"] = te["target_runs"] - te["pred_runs"]
        all_preds.append(te)

        m = eval_predictions(te["target_runs"].values, te["pred_runs"].values)
        rk = evaluate_ranking_metrics(te, "pred_runs")
        season_rows.append({"season": ts, **m, **rk})

    combined = pd.concat(all_preds, ignore_index=True)
    overall = eval_predictions(combined["target_runs"].values, combined["pred_runs"].values)
    by_season = pd.DataFrame(season_rows)
    overall["mean_top10_overlap"] = float(by_season["top10_overlap"].mean())
    overall["mean_spearman"] = float(by_season["spearman_rho"].mean())
    return overall, by_season, combined


# Candidate feature specifications (tested empirically, NOT blindly picked)
FEATURE_SETS = {
    "Baseline (SLR: prev_runs)": ["prev_runs"],
    "Compact Core (5 features)": [
        "prev_runs_per_inn",
        "prev_innings",
        "prev_bat_pos",
        "recent_avg_runs_3y",
        "env_avg_runs_match",
    ],
    "Selected Cricket MLR (7 features)": [
        "prev_runs_per_inn",
        "prev_innings",
        "prev_strike_rate",
        "prev_bat_pos",
        "recent_avg_runs_3y",
        "prev_boundary_pct",
        "env_avg_runs_match",
    ],
    "Selected + Momentum (8 features)": [
        "prev_runs_per_inn",
        "prev_innings",
        "prev_strike_rate",
        "prev_bat_pos",
        "recent_avg_runs_3y",
        "prev_boundary_pct",
        "runs_trend",
        "env_avg_runs_match",
    ],
    "Kitchen-Sink (13 features)": [
        "prev_runs",
        "prev_innings",
        "prev_runs_per_inn",
        "prev_avg_balls",
        "prev_strike_rate",
        "prev_boundary_pct",
        "prev_dot_pct",
        "prev_fifty_plus_rate",
        "prev_bat_pos",
        "prev_pp_share",
        "recent_avg_runs_3y",
        "runs_trend",
        "env_avg_runs_match",
    ],
}

# Final interpretable model specification (will be verified in output!)
FINAL_MODEL_NAME = "Selected Cricket MLR (7 features)"
FINAL_FEATURES = FEATURE_SETS[FINAL_MODEL_NAME]


def plot_feature_correlations(data: pd.DataFrame, corr_df: pd.DataFrame):
    cols = [
        "target_runs", "prev_runs", "recent_avg_runs_3y", "recent_avg_runs_2y",
        "career_avg_runs_prev", "prev_innings", "prev_runs_per_inn", "prev_avg_balls",
        "prev_bat_pos", "prev_fifty_plus_rate", "prev_strike_rate", "prev_boundary_pct",
        "prev_pp_share", "runs_trend", "env_avg_runs_match",
    ]
    labels = [
        "Target Runs (T)", "Prev Runs (T-1)", "3Y Avg Runs", "2Y Avg Runs",
        "Career Avg Runs", "Prev Innings", "Prev Runs/Inn", "Prev Balls/Inn",
        "Prev Bat Pos", "Prev 50+ Rate", "Prev Strike Rate", "Prev Boundary %",
        "Prev PP Share", "Runs Trend", "Era Avg Runs/Match",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 6.2), gridspec_kw={"width_ratios": [1.35, 0.9]})

    # Left: Correlation heatmap
    corr_mat = data[cols].corr()
    corr_mat.index = labels
    corr_mat.columns = labels
    mask = np.triu(np.ones_like(corr_mat, dtype=bool))
    sns.heatmap(
        corr_mat, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
        vmin=-0.8, vmax=1.0, annot_kws={"size": 7.0}, linewidths=0.4, ax=axes[0],
        cbar_kws={"shrink": 0.8},
    )
    axes[0].set_title("Historical Feature Correlation Matrix (Zero Leakage)")
    axes[0].tick_params(axis="x", rotation=45, labelsize=8.0)
    axes[0].tick_params(axis="y", labelsize=8.0)

    # Right: Bar chart of Pearson r with target_runs
    top_c = corr_df.sort_values("corr_with_target", ascending=True)
    bar_colors = [ORANGE_PRIMARY if f in FINAL_FEATURES else SLATE for f in top_c["feature"]]
    axes[1].barh(top_c["feature"], top_c["corr_with_target"], color=bar_colors)
    axes[1].axvline(0, color=NAVY, linewidth=0.9)
    for i, v in enumerate(top_c["corr_with_target"]):
        offset = 0.015 if v >= 0 else -0.015
        ha = "left" if v >= 0 else "right"
        axes[1].text(v + offset, i, f"{v:.2f}", va="center", ha=ha, fontsize=8.0, color=NAVY)
    axes[1].set_xlim(-0.80, 0.80)
    axes[1].set_xlabel("Pearson Correlation (r) with Next-Season Runs")
    axes[1].set_title("Predictive Strength of Pre-Season Factors\n(Orange = Selected MLR Features)")

    fig.text(
        0.5, 0.01,
        "Cricket Insight: Batting order position (negative r: lower number = opener), recent runs, innings, and scoring efficiency are strongest predictors.",
        ha="center", fontsize=8.7, style="italic", color=SLATE,
    )
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(CHARTS_DIR / "06_feature_correlations.png", dpi=180)
    plt.close(fig)


def plot_actual_vs_predicted(preds_df: pd.DataFrame, metrics: dict):
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.7))

    ax = axes[0]
    reg_pts = preds_df[preds_df["target_season_rank"] > 1]
    oc_pts = preds_df[preds_df["target_season_rank"] == 1]

    ax.scatter(reg_pts["target_runs"], reg_pts["pred_runs"], alpha=0.38, s=28, color=NAVY, label="Player-Seasons (2022–26)")
    ax.scatter(oc_pts["target_runs"], oc_pts["pred_runs"], s=95, color=ORANGE_PRIMARY, edgecolor="black", linewidth=0.8, zorder=5, label="Actual Orange Cap Winner")
    lim_max = max(preds_df["target_runs"].max(), preds_df["pred_runs"].max()) + 60
    ax.plot([0, lim_max], [0, lim_max], linestyle="--", color=TEAL, linewidth=1.8, label="Perfect Prediction (y = x)")

    for _, r in oc_pts.iterrows():
        ax.annotate(
            f"{r['batter'].split()[-1]} '{str(int(r['target_season']))[-2:]}",
            (r["target_runs"], r["pred_runs"]),
            xytext=(-50, 6), textcoords="offset points",
            fontsize=8.0, fontweight="bold", color=ORANGE_DARK,
        )

    ax.set_xlim(0, lim_max)
    ax.set_ylim(0, lim_max)
    ax.set_xlabel("Actual Seasonal Runs")
    ax.set_ylabel("Predicted Seasonal Runs (Out-of-Sample)")
    ax.set_title(f"Walk-Forward Actual vs Predicted Runs (2022–2026)\nMAE={metrics['MAE']:.1f} | RMSE={metrics['RMSE']:.1f} | R²={metrics['R2']:.3f}")
    ax.legend(loc="upper left", frameon=True, facecolor="white", fontsize=8.5)

    # Right: Residual distribution
    ax2 = axes[1]
    res = preds_df["residual"]
    sns.histplot(res, kde=True, color=ORANGE_PRIMARY, alpha=0.65, bins=28, ax=ax2)
    ax2.axvline(0, color=NAVY, linestyle="--", linewidth=1.6, label="Zero Error")
    ax2.axvline(res.mean(), color=TEAL, linestyle=":", linewidth=1.6, label=f"Mean Residual ({res.mean():.1f})")
    ax2.set_xlabel("Residual (Actual Runs − Predicted Runs)")
    ax2.set_ylabel("Count of Player-Seasons")
    ax2.set_title("Distribution of Prediction Errors (2022–2026)")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", fontsize=8.5)

    fig.text(
        0.5, 0.01,
        "Cricket Insight: Regression captures baseline run tiers well (mean residual near 0) but under-predicts rare breakout peaks (e.g. Gill '23, Sudharsan '25).",
        ha="center", fontsize=8.7, style="italic", color=SLATE,
    )
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(CHARTS_DIR / "07_actual_vs_predicted.png", dpi=180)
    plt.close(fig)


def plot_walkforward_top10_validation(by_season: pd.DataFrame, preds_df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.8), gridspec_kw={"width_ratios": [1.0, 1.25]})

    # Left: MAE, RMSE, R2 by test season
    ax = axes[0]
    x = np.arange(len(by_season))
    w = 0.35
    b1 = ax.bar(x - w / 2, by_season["MAE"], width=w, color=TEAL, label="MAE (Runs)")
    b2 = ax.bar(x + w / 2, by_season["RMSE"], width=w, color=NAVY, label="RMSE (Runs)")
    for b in b1:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 2, f"{b.get_height():.0f}", ha="center", va="bottom",
                fontsize=7.8, color=TEAL, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.80))
    for b in b2:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 2, f"{b.get_height():.0f}", ha="center", va="bottom",
                fontsize=7.8, color=NAVY, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.80))

    ax2r = ax.twinx()
    ax2r.plot(x, by_season["R2"], marker="o", color=ORANGE_PRIMARY, linewidth=2.2, label="R²")
    ax2r.set_ylim(0, 0.75)
    ax2r.set_ylabel("R² Score", color=ORANGE_PRIMARY)
    ax2r.tick_params(axis="y", labelcolor=ORANGE_PRIMARY)
    ax2r.grid(False)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(s)}\n(Top10: {int(o)}/10)" for s, o in zip(by_season["season"], by_season["top10_overlap"])], fontsize=8.5)
    ax.set_ylim(0, 215)
    ax.set_ylabel("Error in Seasonal Runs")
    ax.set_title("Season-by-Season Walk-Forward Performance")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2r.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8.2, frameon=True, facecolor="white")

    # Right: 2026 Predicted Top 10 vs Actual 2026 Runs
    ax_r = axes[1]
    p26 = preds_df[preds_df["target_season"] == 2026].nlargest(10, "pred_runs").sort_values("pred_runs", ascending=True)
    y = np.arange(len(p26))
    ax_r.barh(y - 0.18, p26["pred_runs"], height=0.36, color=ORANGE_PRIMARY, label="Predicted 2026 Runs (using ≤2025 data)")
    ax_r.barh(y + 0.18, p26["target_runs"], height=0.36, color=NAVY, alpha=0.82, label="Actual 2026 Runs")
    ax_r.set_yticks(y)
    ax_r.set_yticklabels(p26["batter"], fontsize=9.0)
    for i, (_, r) in enumerate(p26.iterrows()):
        ax_r.text(r["pred_runs"] + 8, i - 0.18, f"{r['pred_runs']:.0f}", va="center", fontsize=7.8, color=ORANGE_DARK, fontweight="bold")
        ax_r.text(r["target_runs"] + 8, i + 0.18, f"{r['target_runs']:.0f}", va="center", fontsize=7.8, color=NAVY)
    ax_r.set_xlim(0, max(p26["target_runs"].max(), p26["pred_runs"].max()) + 100)
    ax_r.set_xlabel("Seasonal Runs")
    ax_r.set_title("Backtest Example: 2026 Predicted Top 10 vs Actual Runs")
    ax_r.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=True, facecolor="white", fontsize=8.4)

    fig.text(
        0.5, 0.01,
        "Analytical Question: Can our MLR reliably surface real Orange Cap contenders from strictly prior-season stats?",
        ha="center", fontsize=8.7, style="italic", color=SLATE,
    )
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(CHARTS_DIR / "08_walkforward_top10_validation.png", dpi=180)
    plt.close(fig)


def main():
    apply_style()
    print("=" * 80)
    print("STAGES 4–6: FEATURE SELECTION & CHRONOLOGICAL MLR VALIDATION")
    print("=" * 80)

    matches, reg = load_clean_data()
    ps = compute_player_season_stats(matches, reg)
    env = compute_season_environment(matches, reg)

    data = build_all_lag_data(ps, env, start_season=2009, end_season=2026)
    data.to_csv(TABLES_DIR / "lag_features_history.csv", index=False)
    print(f"\n1. LAG TRANSITION DATASET (min prev_innings = 3, zero leakage)")
    print(f"   Total player-season transitions (2009→2026): {len(data):,}")
    print(f"   Target season range: {data['target_season'].min()}–{data['target_season'].max()}")

    # Stage 5: Correlations & VIF
    cand_cols = [
        "prev_runs", "recent_avg_runs_3y", "recent_avg_runs_2y", "career_avg_runs_prev",
        "prev_innings", "prev_runs_per_inn", "prev_avg_balls", "prev_bat_pos",
        "prev_fifty_plus_rate", "prev_thirty_plus_rate", "prev_strike_rate",
        "prev_boundary_pct", "prev_dot_pct", "prev_pp_share", "prev_inn_share",
        "runs_trend", "env_avg_runs_match",
    ]
    corr_rows = []
    for c in cand_cols:
        r = data[c].corr(data["target_runs"])
        corr_rows.append({"feature": c, "corr_with_target": r})
    corr_df = pd.DataFrame(corr_rows).sort_values("corr_with_target", ascending=False)

    # VIF on the selected final features
    vifs = compute_vif(data, FINAL_FEATURES)
    corr_df["VIF_in_selected"] = corr_df["feature"].map(vifs)
    corr_df.to_csv(TABLES_DIR / "feature_correlations_vif.csv", index=False)

    print("\n2. CORRELATION WITH NEXT-SEASON RUNS & VIF IN SELECTED MODEL")
    print(corr_df.round(3).to_string(index=False))

    # Stage 6: Compare feature sets & recency weighting on walk-forward 2022–2026
    test_seasons = [2022, 2023, 2024, 2025, 2026]
    comp_rows = []
    print("\n3. WALK-FORWARD MODEL COMPARISON (Test Seasons: 2022–2026)")
    for name, feats in FEATURE_SETS.items():
        ov, by_s, _ = walkforward_eval(data, feats, test_seasons, weight_mode="equal", min_train_season=2009)
        comp_rows.append({"model": name, "n_features": len(feats), "weighting": "equal (2009+)", **ov})

    # Test recency weighting and recent-era window empirically on FINAL_FEATURES
    for w_mode, min_s, label in [
        ("exp_0.90", 2009, "exp_decay=0.90"),
        ("exp_0.80", 2009, "exp_decay=0.80"),
        ("equal", 2016, "recent window (2016+)"),
    ]:
        ov, _, _ = walkforward_eval(data, FINAL_FEATURES, test_seasons, weight_mode=w_mode, min_train_season=min_s)
        comp_rows.append({"model": FINAL_MODEL_NAME, "n_features": len(FINAL_FEATURES), "weighting": label, **ov})

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(TABLES_DIR / "model_comparison_walkforward.csv", index=False)
    print(comp_df.round(3).to_string(index=False))

    # Primary selected model detailed evaluation
    overall_wf, by_season_wf, preds_wf = walkforward_eval(
        data, FINAL_FEATURES, test_seasons, weight_mode="equal", min_train_season=2009
    )
    by_season_wf.to_csv(TABLES_DIR / "walkforward_by_season.csv", index=False)
    preds_wf.to_csv(TABLES_DIR / "test_2022_2026_predictions.csv", index=False)

    print(f"\n4. SELECTED MODEL WALK-FORWARD DETAIL ({FINAL_MODEL_NAME}, equal weights 2009+)")
    print(f"   Overall 2022–2026: MAE={overall_wf['MAE']:.2f} | MSE={overall_wf['MSE']:.1f} | RMSE={overall_wf['RMSE']:.2f} | R²={overall_wf['R2']:.4f}")
    print(f"   Mean Top-10 Overlap: {overall_wf['mean_top10_overlap']:.1f}/10 | Mean Spearman rho: {overall_wf['mean_spearman']:.3f}")
    print("\n   By Season:")
    print(by_season_wf.round(3).to_string(index=False))

    # Fit on fixed chronological split (Train: 2009–2022, Test: 2023–2026) as cross-check
    tr_fix = data[data["target_season"] <= 2022]
    te_fix = data[data["target_season"] >= 2023]
    m_fix = LinearRegression().fit(tr_fix[FINAL_FEATURES], tr_fix["target_runs"])
    fix_metrics = eval_predictions(te_fix["target_runs"].values, m_fix.predict(te_fix[FINAL_FEATURES]))
    print(f"\n5. FIXED CHRONOLOGICAL SPLIT CHECK (Train 2009–2022, n={len(tr_fix)} | Test 2023–2026, n={len(te_fix)})")
    print(f"   MAE={fix_metrics['MAE']:.2f} | MSE={fix_metrics['MSE']:.1f} | RMSE={fix_metrics['RMSE']:.2f} | R²={fix_metrics['R2']:.4f}")

    # Fit final model on ALL historical data (2009–2026) to inspect regression equation
    model_all = LinearRegression().fit(data[FINAL_FEATURES], data["target_runs"])
    scaler = StandardScaler().fit(data[FINAL_FEATURES])
    model_std = LinearRegression().fit(scaler.transform(data[FINAL_FEATURES]), data["target_runs"])
    coef_df = pd.DataFrame({
        "feature": FINAL_FEATURES,
        "unstandardized_coef": model_all.coef_,
        "standardized_beta": model_std.coef_,
        "feature_mean": scaler.mean_,
        "feature_std": scaler.scale_,
        "VIF": [vifs[f] for f in FINAL_FEATURES],
    })
    coef_df.loc[len(coef_df)] = {
        "feature": "INTERCEPT",
        "unstandardized_coef": model_all.intercept_,
        "standardized_beta": np.nan,
        "feature_mean": np.nan,
        "feature_std": np.nan,
        "VIF": np.nan,
    }
    coef_df.to_csv(TABLES_DIR / "selected_model_coefficients.csv", index=False)

    print("\n6. FINAL REGRESSION EQUATION (trained on all 2009–2026 transitions, n={})".format(len(data)))
    eq_terms = [f"({c:+.4f} × {f})" for f, c in zip(FINAL_FEATURES, model_all.coef_)]
    print(f"   Predicted_Runs = {model_all.intercept_:.4f} " + " ".join(eq_terms))
    print(coef_df.round(4).to_string(index=False))

    # Print 2026 backtest Top 10
    print("\n7. BACKTEST EXAMPLE: 2026 PREDICTED TOP 10 (trained ONLY on ≤2025)")
    p26 = preds_wf[preds_wf["target_season"] == 2026].nlargest(10, "pred_runs")
    print(p26[["batter", "prev_runs", "prev_innings", "prev_bat_pos", "pred_runs", "target_runs", "target_season_rank", "residual"]].round(1).to_string(index=False))

    # Charts
    plot_feature_correlations(data, corr_df)
    plot_actual_vs_predicted(preds_wf, overall_wf)
    plot_walkforward_top10_validation(by_season_wf, preds_wf)
    print(f"\nSaved 3 modelling charts to {CHARTS_DIR} and 6 tables to {TABLES_DIR}.")


if __name__ == "__main__":
    main()
