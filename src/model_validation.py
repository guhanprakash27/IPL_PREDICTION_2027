"""Stage 5: Expanding-window chronological walk-forward validation & ablations."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from src.feature_engineering import FEATURE_SETS, compute_vif

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False


def make_model_factory() -> dict[str, callable]:
    """Return deterministic model builders for all required regression algorithms."""
    factories = {
        "Baseline (Prev Wickets)": lambda: LinearRegression(),
        "Linear Regression (MLR)": lambda: LinearRegression(),
        "Ridge Regression": lambda: Pipeline([
            ("scaler", StandardScaler()),
            ("ridge", RidgeCV(alphas=np.logspace(-2, 4, 40))),
        ]),
        "Random Forest": lambda: RandomForestRegressor(
            n_estimators=200,
            max_depth=5,
            min_samples_leaf=8,
            random_state=config.RANDOM_STATE,
            n_jobs=1,
        ),
        "Gradient Boosting": lambda: GradientBoostingRegressor(
            n_estimators=160,
            learning_rate=0.035,
            max_depth=2,
            min_samples_leaf=10,
            subsample=0.8,
            random_state=config.RANDOM_STATE,
        ),
    }
    if HAS_XGB:
        factories["XGBoost"] = lambda: XGBRegressor(
            n_estimators=180,
            learning_rate=0.035,
            max_depth=2,
            min_child_weight=8,
            subsample=0.8,
            colsample_bytree=0.85,
            reg_alpha=1.0,
            reg_lambda=5.0,
            objective="reg:squarederror",
            random_state=config.RANDOM_STATE,
            n_jobs=1,
            verbosity=0,
        )
    return factories


def _fit_with_weights(model, X_train, y_train, sample_weight=None):
    """Fit sklearn/pipeline/xgboost estimator with optional sample weights."""
    if sample_weight is None:
        return model.fit(X_train, y_train)
    if isinstance(model, Pipeline):
        last_step = model.steps[-1][0]
        return model.fit(X_train, y_train, **{f"{last_step}__sample_weight": sample_weight})
    return model.fit(X_train, y_train, sample_weight=sample_weight)


def _walk_forward_eval(
    train_df: pd.DataFrame,
    features: list[str],
    model_builder: callable,
    eval_years: list[int],
    decay: float | None = None,
    min_train_year: int | None = None,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Run expanding-window walk-forward validation across `eval_years` with zero leakage."""
    all_preds = []
    season_rows = []

    for test_year in eval_years:
        tr = train_df[train_df["target_year"] < test_year].copy()
        if min_train_year is not None:
            tr = tr[tr["target_year"] >= min_train_year].copy()
        te = train_df[train_df["target_year"] == test_year].copy()
        if tr.empty or te.empty:
            continue

        X_tr = tr[features].values.astype(float)
        y_tr = tr["target_wickets"].values.astype(float)
        X_te = te[features].values.astype(float)
        y_te = te["target_wickets"].values.astype(float)

        sw = None
        if decay is not None:
            max_y = tr["target_year"].max()
            sw = np.power(decay, max_y - tr["target_year"].values)

        model = model_builder()
        _fit_with_weights(model, X_tr, y_tr, sample_weight=sw)
        y_pred = np.clip(model.predict(X_te), 0.0, None)

        te_res = te[["bowler", "target_year", "prev_year", "prev_team", "prev_wickets", "target_wickets", "target_innings"]].copy()
        te_res["predicted_wickets"] = y_pred
        te_res["residual"] = te_res["target_wickets"] - te_res["predicted_wickets"]
        te_res["pred_rank"] = te_res["predicted_wickets"].rank(ascending=False, method="min").astype(int)
        te_res["actual_rank"] = te_res["target_wickets"].rank(ascending=False, method="min").astype(int)
        all_preds.append(te_res)

        # Top-10 overlap & Purple Cap winner rank
        top10_pred = set(te_res.sort_values("predicted_wickets", ascending=False).head(10)["bowler"])
        top10_actual = set(te_res.sort_values("target_wickets", ascending=False).head(10)["bowler"])
        overlap = len(top10_pred & top10_actual)

        # Actual Purple Cap winner in the dataset (from bowler_seasons!)
        pc_row = te_res.sort_values("target_wickets", ascending=False).iloc[0]
        mae_y = float(mean_absolute_error(y_te, y_pred))
        rmse_y = float(np.sqrt(mean_squared_error(y_te, y_pred)))
        r2_y = float(r2_score(y_te, y_pred))
        rho_y = float(spearmanr(y_te, y_pred).statistic)

        season_rows.append(
            {
                "test_year": int(test_year),
                "n_train": int(len(tr)),
                "n_test": int(len(te)),
                "mae": mae_y,
                "rmse": rmse_y,
                "r2": r2_y,
                "spearman_rho": rho_y,
                "top10_overlap": int(overlap),
                "actual_top_bowler": str(pc_row["bowler"]),
                "actual_top_wickets": int(pc_row["target_wickets"]),
                "model_rank_of_winner": int(pc_row["pred_rank"]),
                "winner_pred_wickets": float(pc_row["predicted_wickets"]),
            }
        )

    oof = pd.concat(all_preds, ignore_index=True)
    season_df = pd.DataFrame(season_rows)

    summary = {
        "n_oof": int(len(oof)),
        "mae": float(mean_absolute_error(oof["target_wickets"], oof["predicted_wickets"])),
        "rmse": float(np.sqrt(mean_squared_error(oof["target_wickets"], oof["predicted_wickets"]))),
        "r2": float(r2_score(oof["target_wickets"], oof["predicted_wickets"])),
        "spearman_rho": float(spearmanr(oof["target_wickets"], oof["predicted_wickets"]).statistic),
        "avg_top10_overlap": float(season_df["top10_overlap"].mean()),
        "avg_winner_rank": float(season_df["model_rank_of_winner"].mean()),
        "winner_in_top10_count": int((season_df["model_rank_of_winner"] <= 10).sum()),
        "n_seasons": int(len(season_df)),
    }
    return summary, season_df, oof


def run_validation() -> dict:
    """Compare feature sets, all 5+ ML algorithms, and recency weighting schemes."""
    train_df = pd.read_csv(config.DATA_PROCESSED_DIR / "ml_training_dataset.csv")
    bowl_season = pd.read_csv(config.DATA_PROCESSED_DIR / "bowler_seasons.csv")

    eval_years_full = list(range(config.WALK_FORWARD_START_YEAR, config.LATEST_HISTORICAL_SEASON + 1))
    eval_years_recent = list(range(config.WALK_FORWARD_PRIMARY_START_YEAR, config.LATEST_HISTORICAL_SEASON + 1))

    print(f"[Validate] Walk-forward full window: {eval_years_full[0]}–{eval_years_full[-1]} ({len(eval_years_full)} seasons)")
    print(f"[Validate] Walk-forward recent window: {eval_years_recent[0]}–{eval_years_recent[-1]} ({len(eval_years_recent)} seasons)")

    def _eval_recent_from_oof(oof_df: pd.DataFrame, sea_df: pd.DataFrame) -> dict:
        rec_oof = oof_df[oof_df["target_year"] >= config.WALK_FORWARD_PRIMARY_START_YEAR]
        rec_sea = sea_df[sea_df["test_year"] >= config.WALK_FORWARD_PRIMARY_START_YEAR]
        return {
            "mae": float(mean_absolute_error(rec_oof["target_wickets"], rec_oof["predicted_wickets"])),
            "rmse": float(np.sqrt(mean_squared_error(rec_oof["target_wickets"], rec_oof["predicted_wickets"]))),
            "r2": float(r2_score(rec_oof["target_wickets"], rec_oof["predicted_wickets"])),
            "spearman_rho": float(spearmanr(rec_oof["target_wickets"], rec_oof["predicted_wickets"]).statistic),
            "avg_top10_overlap": float(rec_sea["top10_overlap"].mean()),
        }

    # 1. Feature set ablation using OLS (Linear Regression) to pick a clean, parsimonious core
    ablation_rows = []
    for fs_name, cols in FEATURE_SETS.items():
        s_full, sea_f, oof_f = _walk_forward_eval(train_df, cols, LinearRegression, eval_years_full)
        s_rec = _eval_recent_from_oof(oof_f, sea_f)
        ablation_rows.append(
            {
                "feature_set": fs_name,
                "n_features": len(cols),
                "features": ", ".join(cols),
                "full_mae": s_full["mae"],
                "full_rmse": s_full["rmse"],
                "full_r2": s_full["r2"],
                "full_spearman": s_full["spearman_rho"],
                "full_top10": s_full["avg_top10_overlap"],
                "rec_mae": s_rec["mae"],
                "rec_rmse": s_rec["rmse"],
                "rec_r2": s_rec["r2"],
                "rec_spearman": s_rec["spearman_rho"],
                "rec_top10": s_rec["avg_top10_overlap"],
            }
        )
    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(config.TABLES_DIR / "04_feature_set_ablation.csv", index=False)

    # Use `selected_core_6` for primary model comparison (lowest VIF & highest Top-10 overlap across CV!)
    core_features = FEATURE_SETS["selected_core_6"]
    vif_df = compute_vif(train_df, core_features)
    vif_df.to_csv(config.TABLES_DIR / "04_selected_features_vif.csv", index=False)

    # 2. Compare ALL regression algorithms on the full (2019–2026) and recent (2022–2026) walk-forward tests
    factories = make_model_factory()
    model_rows = []
    all_model_oofs: dict[str, pd.DataFrame] = {}
    all_model_seasons: dict[str, pd.DataFrame] = {}

    for m_name, builder in factories.items():
        feats = FEATURE_SETS["baseline_prev_wkts"] if m_name.startswith("Baseline") else core_features
        s_full, sea_full, oof_full = _walk_forward_eval(train_df, feats, builder, eval_years_full)
        s_rec = _eval_recent_from_oof(oof_full, sea_full)
        all_model_oofs[m_name] = oof_full
        all_model_seasons[m_name] = sea_full
        model_rows.append(
            {
                "model": m_name,
                "n_features": len(feats),
                "full_mae": s_full["mae"],
                "full_rmse": s_full["rmse"],
                "full_r2": s_full["r2"],
                "full_spearman": s_full["spearman_rho"],
                "full_top10": s_full["avg_top10_overlap"],
                "full_winner_in_top10": f"{s_full['winner_in_top10_count']}/{s_full['n_seasons']}",
                "full_avg_winner_rank": s_full["avg_winner_rank"],
                "rec_mae": s_rec["mae"],
                "rec_rmse": s_rec["rmse"],
                "rec_r2": s_rec["r2"],
                "rec_spearman": s_rec["spearman_rho"],
                "rec_top10": s_rec["avg_top10_overlap"],
            }
        )

    model_comp_df = pd.DataFrame(model_rows).sort_values("full_rmse").reset_index(drop=True)
    model_comp_df.to_csv(config.TABLES_DIR / "04_model_comparison.csv", index=False)

    # Also test recency weighting on the best linear & tree candidates (report transparently!)
    recency_rows = []
    for label, decay, min_y in [
        ("Equal weighting (2009+)", None, None),
        ("Recency decay 0.90", 0.90, None),
        ("Recency decay 0.80", 0.80, None),
        ("Drop pre-2016 seasons", None, 2016),
    ]:
        s_full, sea_f, oof_f = _walk_forward_eval(train_df, core_features, LinearRegression, eval_years_full, decay=decay, min_train_year=min_y)
        s_rec = _eval_recent_from_oof(oof_f, sea_f)
        recency_rows.append(
            {
                "weighting_scheme": label,
                "full_mae": s_full["mae"],
                "full_rmse": s_full["rmse"],
                "full_r2": s_full["r2"],
                "full_top10": s_full["avg_top10_overlap"],
                "rec_mae": s_rec["mae"],
                "rec_rmse": s_rec["rmse"],
                "rec_r2": s_rec["r2"],
                "rec_top10": s_rec["avg_top10_overlap"],
            }
        )
    recency_df = pd.DataFrame(recency_rows)
    recency_df.to_csv(config.TABLES_DIR / "04_recency_weighting_ablation.csv", index=False)

    # 3. Also run Fixed Chronological Split Cross-Check (Train 2009–2022 -> Test 2023–2026)
    tr_fix = train_df[train_df["target_year"] <= 2022]
    te_fix = train_df[train_df["target_year"] >= 2023]
    fixed_rows = []
    for m_name, builder in factories.items():
        feats = FEATURE_SETS["baseline_prev_wkts"] if m_name.startswith("Baseline") else core_features
        m = builder()
        m.fit(tr_fix[feats].values.astype(float), tr_fix["target_wickets"].values.astype(float))
        pred = np.clip(m.predict(te_fix[feats].values.astype(float)), 0.0, None)
        fixed_rows.append(
            {
                "model": m_name,
                "n_train": int(len(tr_fix)),
                "n_test": int(len(te_fix)),
                "mae": float(mean_absolute_error(te_fix["target_wickets"], pred)),
                "rmse": float(np.sqrt(mean_squared_error(te_fix["target_wickets"], pred))),
                "r2": float(r2_score(te_fix["target_wickets"], pred)),
                "spearman_rho": float(spearmanr(te_fix["target_wickets"], pred).statistic),
            }
        )
    fixed_df = pd.DataFrame(fixed_rows).sort_values("rmse").reset_index(drop=True)
    fixed_df.to_csv(config.TABLES_DIR / "04_fixed_split_crosscheck.csv", index=False)

    # 4. Also compare top models on kitchen_sink_14 (transparency check)
    ks_rows = []
    for m_name, builder in factories.items():
        if m_name.startswith("Baseline"):
            continue
        s_full, _, _ = _walk_forward_eval(train_df, FEATURE_SETS["kitchen_sink_14"], builder, eval_years_full)
        ks_rows.append(
            {
                "model": f"{m_name} (14 feat)",
                "full_mae": s_full["mae"],
                "full_rmse": s_full["rmse"],
                "full_r2": s_full["r2"],
                "full_spearman": s_full["spearman_rho"],
                "full_top10": s_full["avg_top10_overlap"],
            }
        )
    ks_df = pd.DataFrame(ks_rows).sort_values("full_rmse").reset_index(drop=True)
    ks_df.to_csv(config.TABLES_DIR / "04_kitchen_sink_comparison.csv", index=False)

    # Select winning model strictly by chronological walk-forward RMSE (excluding Baseline)
    candidates = model_comp_df[~model_comp_df["model"].str.startswith("Baseline")].copy()
    best_model_name = str(candidates.iloc[0]["model"])
    best_row = candidates.iloc[0]

    # Save best model's season-by-season walk-forward results enriched with OFFICIAL Purple Cap winner
    best_sea = all_model_seasons[best_model_name].copy()
    best_oof = all_model_oofs[best_model_name].copy()

    # Cross-reference official season Purple Cap winner (in case a debutant/returning bowler won)
    official_pc = bowl_season[bowl_season["season_rank"] == 1][["year", "bowler", "wickets", "team"]].rename(
        columns={"year": "test_year", "bowler": "official_pc_winner", "wickets": "official_pc_wickets", "team": "official_pc_team"}
    )
    best_sea = best_sea.merge(official_pc, on="test_year", how="left")
    # Look up the model's rank for the official Purple Cap winner if eligible in OOF
    off_ranks = []
    for _, r in best_sea.iterrows():
        y = int(r["test_year"])
        w = r["official_pc_winner"]
        m_sub = best_oof[(best_oof["target_year"] == y) & (best_oof["bowler"] == w)]
        off_ranks.append(int(m_sub["pred_rank"].iloc[0]) if not m_sub.empty else -1)
    best_sea["official_pc_pred_rank"] = off_ranks
    best_sea.to_csv(config.TABLES_DIR / "04_best_model_season_by_season.csv", index=False)
    best_oof.to_csv(config.TABLES_DIR / "04_best_model_oof_predictions.csv", index=False)

    # Also save Linear Regression & Ridge season-by-season OOF for interpretability comparison
    if "Linear Regression (MLR)" in all_model_oofs:
        all_model_oofs["Linear Regression (MLR)"].to_csv(config.TABLES_DIR / "04_mlr_oof_predictions.csv", index=False)
    if "Ridge Regression" in all_model_oofs:
        all_model_oofs["Ridge Regression"].to_csv(config.TABLES_DIR / "04_ridge_oof_predictions.csv", index=False)

    # Save 2026 backtest Top 10 for the chosen model
    bt26 = (
        best_oof[best_oof["target_year"] == 2026]
        .sort_values("predicted_wickets", ascending=False)
        .head(10)
        .copy()
    )
    bt26.to_csv(config.TABLES_DIR / "04_backtest_2026_top10.csv", index=False)

    selection_summary = {
        "best_model_name": best_model_name,
        "selected_features": core_features,
        "n_features": len(core_features),
        "has_xgboost": HAS_XGB,
        "eval_years_full": eval_years_full,
        "eval_years_recent": eval_years_recent,
        "full_metrics": {
            "mae": float(best_row["full_mae"]),
            "rmse": float(best_row["full_rmse"]),
            "r2": float(best_row["full_r2"]),
            "spearman_rho": float(best_row["full_spearman"]),
            "avg_top10_overlap": float(best_row["full_top10"]),
            "avg_winner_rank": float(best_row["full_avg_winner_rank"]),
        },
        "recent_metrics": {
            "mae": float(best_row["rec_mae"]),
            "rmse": float(best_row["rec_rmse"]),
            "r2": float(best_row["rec_r2"]),
            "spearman_rho": float(best_row["rec_spearman"]),
            "avg_top10_overlap": float(best_row["rec_top10"]),
        },
        "fixed_split_best": fixed_df[fixed_df["model"] == best_model_name].iloc[0].to_dict(),
        "baseline_full_rmse": float(model_comp_df.loc[model_comp_df["model"].str.startswith("Baseline"), "full_rmse"].iloc[0]),
        "baseline_full_mae": float(model_comp_df.loc[model_comp_df["model"].str.startswith("Baseline"), "full_mae"].iloc[0]),
        "baseline_full_top10": float(model_comp_df.loc[model_comp_df["model"].str.startswith("Baseline"), "full_top10"].iloc[0]),
        "baseline_full_r2": float(model_comp_df.loc[model_comp_df["model"].str.startswith("Baseline"), "full_r2"].iloc[0]),
        "baseline_full_spearman": float(model_comp_df.loc[model_comp_df["model"].str.startswith("Baseline"), "full_spearman"].iloc[0]),
    }
    with open(config.TABLES_DIR / "04_validation_summary.json", "w", encoding="utf-8") as f:
        json.dump(selection_summary, f, indent=2)

    print("\n[Validate] === Model Comparison (2019–2026 Walk-Forward, sorted by RMSE) ===")
    print(model_comp_df[["model", "n_features", "full_mae", "full_rmse", "full_r2", "full_spearman", "full_top10", "full_winner_in_top10"]].to_string(index=False))
    print(f"\n[Validate] Best model by chronological walk-forward RMSE: {best_model_name}")
    print(f"[Validate] VIF range for {len(core_features)} selected features: {vif_df['vif'].min():.2f} – {vif_df['vif'].max():.2f}")
    return selection_summary


if __name__ == "__main__":
    run_validation()
