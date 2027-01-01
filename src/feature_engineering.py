"""Stage 4: Zero-leakage pre-season bowling feature engineering."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config

# Full candidate pool of strictly pre-season bowling features (<= T-1)
ALL_CANDIDATE_FEATURES = [
    "prev_wickets",
    "prev_wkts_per_inn",
    "prev_innings",
    "prev_balls",
    "prev_balls_per_inn",
    "prev_econ",
    "prev_bowl_avg",
    "prev_bowl_sr",
    "prev_dot_pct",
    "prev_maidens",
    "prev_boundary_runs_pct",
    "prev_extras_per_over",
    "prev_wicketless_rate",
    "prev_wkts_std",
    "prev_top_inn_wkt_share",
    "prev_pp_share",
    "prev_mid_share",
    "prev_death_share",
    "prev_3w_plus",
    "recent_avg_wkts_2y",
    "recent_avg_wkts_3y",
    "recent_avg_econ_3y",
    "recent_avg_sr_3y",
    "recent_avg_dot_pct_3y",
    "career_avg_wkts_prev",
    "seasons_played_prev",
    "wkts_trend",
    "env_avg_wkts_match",
    "env_league_econ",
    "env_league_sr",
    "env_avg_runs_match",
]

# Feature sets tested in chronological walk-forward validation (parsimony comparison)
FEATURE_SETS: dict[str, list[str]] = {
    "baseline_prev_wkts": ["prev_wickets"],
    "compact_5": [
        "prev_wkts_per_inn",
        "prev_innings",
        "prev_econ",
        "recent_avg_wkts_3y",
        "prev_death_share",
    ],
    "selected_core_6": [
        "prev_balls",
        "prev_wkts_per_inn",
        "prev_econ",
        "prev_dot_pct",
        "recent_avg_wkts_3y",
        "env_league_econ",
    ],
    "selected_core_7_role": [
        "prev_balls",
        "prev_wkts_per_inn",
        "prev_econ",
        "prev_dot_pct",
        "prev_death_share",
        "recent_avg_wkts_3y",
        "env_league_econ",
    ],
    "selected_core_9": [
        "prev_wkts_per_inn",
        "prev_innings",
        "prev_balls_per_inn",
        "prev_econ",
        "prev_dot_pct",
        "prev_death_share",
        "prev_pp_share",
        "recent_avg_wkts_3y",
        "env_league_econ",
    ],
    "kitchen_sink_14": [
        "prev_wickets",
        "prev_wkts_per_inn",
        "prev_innings",
        "prev_balls_per_inn",
        "prev_econ",
        "prev_bowl_sr",
        "prev_dot_pct",
        "prev_maidens",
        "prev_wicketless_rate",
        "prev_top_inn_wkt_share",
        "prev_pp_share",
        "prev_death_share",
        "recent_avg_wkts_3y",
        "env_league_econ",
    ],
}


def _safe_rate_cap(s: pd.Series, cap_value: float) -> pd.Series:
    """Replace inf/NaN bowling averages or strike rates (from 0-wicket seasons) with a sensible cap."""
    out = s.replace([np.inf, -np.inf], np.nan).fillna(cap_value)
    return out.clip(lower=0.0, upper=cap_value)


def build_feature_table(
    bowl_season: pd.DataFrame | None = None,
    season_env: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build strictly leak-free (bowler, target_year) rows where ALL features come
    strictly from years <= target_year - 1.

    Returns:
      train_df: historical rows (target_year in 2009..2026) with actual `target_wickets`.
      pred_2027_df: pre-2027 rows (target_year = 2027) using strictly <= 2026 stats.
    """
    if bowl_season is None:
        bowl_season = pd.read_csv(config.DATA_PROCESSED_DIR / "bowler_seasons.csv")
    if season_env is None:
        season_env = pd.read_csv(config.DATA_PROCESSED_DIR / "season_environment.csv")

    bs = bowl_season.sort_values(["bowler", "year"]).copy()
    env_lookup = season_env.set_index("year")

    # Pre-index each bowler's historical seasons for strictly causal lookback
    records_hist: list[dict] = []
    records_2027: list[dict] = []

    # Prepare fast lookup of actual target wickets (year, bowler) -> wickets
    actual_lookup = bs.set_index(["bowler", "year"])["wickets"].to_dict()
    actual_inns_lookup = bs.set_index(["bowler", "year"])["innings"].to_dict()
    actual_team_lookup = bs.set_index(["bowler", "year"])["team"].to_dict()

    for bowler, grp in bs.groupby("bowler", sort=True):
        grp = grp.sort_values("year").reset_index(drop=True)
        years_played = grp["year"].tolist()

        # For every season `prev_y` played by this bowler, build features predicting `target_y = prev_y + 1`
        for idx in range(len(grp)):
            prev_row = grp.iloc[idx]
            prev_y = int(prev_row["year"])
            target_y = prev_y + 1

            # Strict pre-season eligibility filter (applied ONLY to T-1!)
            if prev_row["innings"] < config.MIN_PREV_INNINGS:
                continue
            if prev_row["overs_float"] < config.MIN_PREV_OVERS:
                continue

            # Historical window strictly <= prev_y
            hist = grp.iloc[: idx + 1].copy()
            hist_2y = hist[hist["year"] >= prev_y - 1]
            hist_3y = hist[hist["year"] >= prev_y - 2]

            # Trend slope (wickets/year) across up to last 3 played seasons
            if len(hist_3y) >= 2:
                wkts_trend = float(np.polyfit(hist_3y["year"].values, hist_3y["wickets"].values, 1)[0])
            else:
                wkts_trend = 0.0

            # Environment metrics strictly from prev_y (T-1)
            env_row = env_lookup.loc[prev_y]

            # Handle 0-wicket edge cases cleanly with league-tail caps (no leakage!)
            prev_avg_clean = float(prev_row["bowl_avg"]) if pd.notna(prev_row["bowl_avg"]) and np.isfinite(prev_row["bowl_avg"]) else 75.0
            prev_avg_clean = min(max(prev_avg_clean, 0.0), 75.0)
            prev_sr_clean = float(prev_row["bowl_sr"]) if pd.notna(prev_row["bowl_sr"]) and np.isfinite(prev_row["bowl_sr"]) else 60.0
            prev_sr_clean = min(max(prev_sr_clean, 0.0), 60.0)

            avg_econ_3y = float(hist_3y["runs"].sum() / (hist_3y["balls"].sum() / 6.0)) if hist_3y["balls"].sum() > 0 else float(env_row["env_league_econ"])
            avg_sr_3y = float(hist_3y["balls"].sum() / hist_3y["wickets"].sum()) if hist_3y["wickets"].sum() > 0 else 60.0
            avg_sr_3y = min(avg_sr_3y, 60.0)
            avg_dot_3y = float(100.0 * hist_3y["dots"].sum() / hist_3y["balls"].sum()) if hist_3y["balls"].sum() > 0 else float(env_row["env_league_dot_pct"])

            feat = {
                "bowler": bowler,
                "prev_year": prev_y,
                "target_year": target_y,
                "prev_team": str(prev_row["team"]),
                "prev_wickets": float(prev_row["wickets"]),
                "prev_wkts_per_inn": float(prev_row["wkts_per_inn"]),
                "prev_innings": float(prev_row["innings"]),
                "prev_matches": float(prev_row["matches"]),
                "prev_balls": float(prev_row["balls"]),
                "prev_overs": float(prev_row["overs_float"]),
                "prev_balls_per_inn": float(prev_row["balls_per_inn"]),
                "prev_runs": float(prev_row["runs"]),
                "prev_econ": float(prev_row["econ"]),
                "prev_bowl_avg": prev_avg_clean,
                "prev_bowl_sr": prev_sr_clean,
                "prev_dot_pct": float(prev_row["dot_pct"]),
                "prev_maidens": float(prev_row["maidens"]),
                "prev_boundary_runs_pct": float(prev_row["boundary_runs_pct"]) if pd.notna(prev_row["boundary_runs_pct"]) else 0.0,
                "prev_extras_per_over": float(prev_row["extras_per_over"]) if pd.notna(prev_row["extras_per_over"]) else 0.0,
                "prev_wicketless_rate": float(prev_row["wicketless_rate"]),
                "prev_wkts_std": float(prev_row["wkts_std"]),
                "prev_top_inn_wkt_share": float(prev_row["top_inn_wkt_share"]),
                "prev_pp_share": float(prev_row["pp_share"]),
                "prev_mid_share": float(prev_row["mid_share"]),
                "prev_death_share": float(prev_row["death_share"]),
                "prev_3w_plus": float(prev_row["wkts_3plus"]),
                "recent_avg_wkts_2y": float(hist_2y["wickets"].mean()),
                "recent_avg_wkts_3y": float(hist_3y["wickets"].mean()),
                "recent_avg_econ_3y": avg_econ_3y,
                "recent_avg_sr_3y": avg_sr_3y,
                "recent_avg_dot_pct_3y": avg_dot_3y,
                "career_avg_wkts_prev": float(hist["wickets"].mean()),
                "seasons_played_prev": float(len(hist)),
                "seasons_in_3y_window": int(len(hist_3y)),
                "wkts_trend": wkts_trend,
                "env_avg_wkts_match": float(env_row["env_avg_wkts_match"]),
                "env_league_econ": float(env_row["env_league_econ"]),
                "env_league_sr": float(env_row["env_league_sr"]),
                "env_avg_runs_match": float(env_row["env_avg_runs_match"]),
            }

            if target_y == config.TARGET_SEASON and prev_y == config.LATEST_HISTORICAL_SEASON:
                records_2027.append(feat)
            elif target_y <= config.LATEST_HISTORICAL_SEASON:
                # CRITICAL NO-LEAKAGE DECISION:
                # Do NOT drop injured players who only played 1-2 games in target_y!
                # Only require the bowler actually appeared in target_y (otherwise franchise release/absence).
                if (bowler, target_y) in actual_lookup:
                    feat["target_wickets"] = float(actual_lookup[(bowler, target_y)])
                    feat["target_innings"] = float(actual_inns_lookup[(bowler, target_y)])
                    feat["target_team"] = str(actual_team_lookup[(bowler, target_y)])
                    records_hist.append(feat)

    train_df = pd.DataFrame(records_hist).sort_values(["target_year", "bowler"]).reset_index(drop=True)
    pred_2027_df = pd.DataFrame(records_2027).sort_values("bowler").reset_index(drop=True)

    # Save processed modeling tables
    train_df.to_csv(config.DATA_PROCESSED_DIR / "ml_training_dataset.csv", index=False)
    pred_2027_df.to_csv(config.DATA_PROCESSED_DIR / "ml_features_2027.csv", index=False)

    # Compute correlation with next-season wickets for feature diagnostics
    corr_rows = []
    for col in ALL_CANDIDATE_FEATURES:
        r = train_df[col].corr(train_df["target_wickets"])
        corr_rows.append({"feature": col, "pearson_r": float(r)})
    corr_df = pd.DataFrame(corr_rows).sort_values("pearson_r", key=abs, ascending=False).reset_index(drop=True)
    corr_df.to_csv(config.TABLES_DIR / "03_feature_correlations.csv", index=False)

    print(
        f"[Features] Built historical ML table: {len(train_df):,} bowler-seasons "
        f"({train_df['target_year'].min()}–{train_df['target_year'].max()}) | "
        f"2027 eligible pool: {len(pred_2027_df)} bowlers."
    )
    print("[Features] Top 8 features by |Pearson r| with next-season wickets:")
    for _, row in corr_df.head(8).iterrows():
        print(f"    {row['feature']:<26s} r = {row['pearson_r']:+.3f}")

    return train_df, pred_2027_df


def compute_vif(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Compute Variance Inflation Factor (VIF) for each feature using OLS R²."""
    from sklearn.linear_model import LinearRegression

    X = df[features].dropna().values.astype(float)
    rows = []
    for i, feat in enumerate(features):
        y_i = X[:, i]
        X_other = np.delete(X, i, axis=1)
        if X_other.shape[1] == 0:
            vif = 1.0
        else:
            lr = LinearRegression().fit(X_other, y_i)
            r2 = lr.score(X_other, y_i)
            vif = float(1.0 / (1.0 - r2)) if r2 < 0.9999 else float("inf")
        rows.append({"feature": feat, "vif": round(vif, 3)})
    return pd.DataFrame(rows).sort_values("vif", ascending=False).reset_index(drop=True)


if __name__ == "__main__":
    build_feature_table()
