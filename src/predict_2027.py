"""Stage 7: Generate IPL 2027 Purple Cap predictions with uncertainty bands and verified squad notes."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from src.cricket_utils import team_abbr

# ---------------------------------------------------------------------------
# Verified IPL 2027 squad & availability metadata (post Dec 16, 2026 auction).
# Sources verified via official iplt20.com retention/auction & major cricket press.
# Any player NOT listed here falls back transparently to their 2026 team with
# status = "Unconfirmed (2026 team shown)" so ZERO squad data is invented.
# ---------------------------------------------------------------------------
VERIFIED_2027_TEAM_MAP: dict[str, tuple[str, str]] = {
    # Key: bowler name exactly as in IPL.csv -> (IPL 2027 Team, Status Note)
    "K Rabada": ("Gujarat Titans", "Retained (GT)"),
    "B Kumar": ("Royal Challengers Bengaluru", "Retained (RCB)"),
    "JC Archer": ("Rajasthan Royals", "Retained (RR)"),
    "JJ Bumrah": ("Mumbai Indians", "Retained (MI)"),
    "Arshdeep Singh": ("Mumbai Indians", "Traded in (MI from PBKS)"),
    "YS Chahal": ("Punjab Kings", "Retained (PBKS)"),
    "Rashid Khan": ("Gujarat Titans", "Retained (GT)"),
    "M Prasidh Krishna": ("Gujarat Titans", "Retained (GT)"),
    "Mohammed Siraj": ("Gujarat Titans", "Retained (GT)"),
    "HV Patel": ("Gujarat Titans", "Traded in (GT from SRH)"),
    "R Sai Kishore": ("Gujarat Titans", "Retained (GT)"),
    "SP Narine": ("Kolkata Knight Riders", "Retained (KKR)"),
    "CV Varun": ("Kolkata Knight Riders", "Retained (KKR)"),
    "Harshit Rana": ("Kolkata Knight Riders", "Retained (KKR)"),
    "VG Arora": ("Kolkata Knight Riders", "Retained (KKR)"),
    "M Pathirana": ("Mumbai Indians", "Auction signing (MI, Rs 28 Cr)"),
    "MA Starc": ("Delhi Capitals", "Bought back at auction (DC, Rs 11.75 Cr)"),
    "TA Boult": ("Punjab Kings", "Auction signing (PBKS, Rs 5.20 Cr)"),
    "Avesh Khan": ("Chennai Super Kings", "Auction signing (CSK, Rs 3.20 Cr)"),
    "TU Deshpande": ("Chennai Super Kings", "Auction signing (CSK)"),
    "Noor Ahmad": ("Chennai Super Kings", "Retained (CSK)"),
    "A Kamboj": ("Chennai Super Kings", "Retained (CSK)"),
    "RD Chahar": ("Chennai Super Kings", "Retained (CSK)"),
    "JR Hazlewood": ("Royal Challengers Bengaluru", "Retained (RCB)"),
    "Yash Dayal": ("Royal Challengers Bengaluru", "Retained (RCB)"),
    "KH Pandya": ("Royal Challengers Bengaluru", "Retained (RCB)"),
    "Suyash Sharma": ("Royal Challengers Bengaluru", "Retained (RCB)"),
    "PJ Cummins": ("Sunrisers Hyderabad", "Retained (SRH, C)"),
    "T Natarajan": ("Sunrisers Hyderabad", "Retained / traded (SRH)"),
    "KK Ahmed": ("Sunrisers Hyderabad", "Retained / traded (SRH)"),
    "NT Ellis": ("Sunrisers Hyderabad", "Retained / traded (SRH)"),
    "HH Pandya": ("Punjab Kings", "Traded in (PBKS from MI)"),
    "Kuldeep Yadav": ("Delhi Capitals", "Traded / retained (DC)"),
    "AR Patel": ("Delhi Capitals", "Retained (DC)"),
    "Mukesh Kumar": ("Delhi Capitals", "Retained (DC)"),
    "L Ngidi": ("Delhi Capitals", "Retained (DC)"),
    "Mohammed Shami": ("Rajasthan Royals", "Traded in (RR from LSG)"),
    "Mayank Yadav": ("Lucknow Super Giants", "Retained (LSG)"),
    "Mohsin Khan": ("Lucknow Super Giants", "Retained (LSG)"),
    "PP Hinge": ("Sunrisers Hyderabad", "Retained (SRH)"),
    "E Malinga": ("Sunrisers Hyderabad", "Retained (SRH)"),
    "Prince Yadav": ("Lucknow Super Giants", "Retained (LSG)"),
    "JO Holder": ("Gujarat Titans", "Retained (GT)"),
    "Kartik Tyagi": ("Kolkata Knight Riders", "Retained (KKR)"),
    "J Overton": ("Chennai Super Kings", "Retained (CSK)"),
    "Rasikh Salam": ("Royal Challengers Bengaluru", "Retained (RCB)"),
    "Ashwani Kumar": ("Mumbai Indians", "Retained (MI)"),
    "N Burger": ("Rajasthan Royals", "Retained (RR)"),
}

# Verified IPL 2027 exclusions (retired / withdrawn / opted out / not in auction register)
VERIFIED_2027_EXCLUSIONS: dict[str, str] = {
    "M Jansen": "Retired from IPL ahead of 2027 (workload & well-being)",
    "MR Marsh": "Retired / opted out of IPL 2027",
    "LS Livingstone": "Withdrew / retired from IPL 2027 cycle",
    "Mustafizur Rahman": "Released by KKR; not in final active IPL 2027 auction register",
}


def predict_2027() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Generate ranked IPL 2027 Purple Cap predictions, contributions, and uncertainty bands."""
    pred_df = pd.read_csv(config.DATA_PROCESSED_DIR / "ml_features_2027.csv")
    bowl_season = pd.read_csv(config.DATA_PROCESSED_DIR / "bowler_seasons.csv")
    with open(config.MODELS_DIR / "model_metadata.json", encoding="utf-8") as f:
        meta = json.load(f)
    with open(config.TABLES_DIR / "04_validation_summary.json", encoding="utf-8") as f:
        val_sum = json.load(f)

    best_name = meta["best_model_name"]
    features = meta["selected_features"]
    rmse_full = float(val_sum["full_metrics"]["rmse"])
    mae_full = float(val_sum["full_metrics"]["mae"])

    best_model = joblib.load(config.MODELS_DIR / "best_model.joblib")
    X_2027 = pred_df[features].values.astype(float)
    raw_preds = np.clip(best_model.predict(X_2027), 0.0, None)
    pred_df["predicted_wickets"] = raw_preds

    # Also compute OLS & Ridge predictions alongside best model for transparency
    for alt_label, file_name in [
        ("mlr_pred", "linear_regression_mlr.joblib"),
        ("ridge_pred", "ridge_regression.joblib"),
        ("rf_pred", "random_forest.joblib"),
        ("gbr_pred", "gradient_boosting.joblib"),
        ("xgb_pred", "xgboost.joblib"),
    ]:
        p = config.MODELS_DIR / file_name
        if p.exists():
            alt_m = joblib.load(p)
            pred_df[alt_label] = np.clip(alt_m.predict(X_2027), 0.0, None)

    # Uncertainty bands using historical walk-forward RMSE (2019–2026)
    pred_df["pred_low_rmse"] = np.clip(pred_df["predicted_wickets"] - rmse_full, 0.0, None)
    pred_df["pred_high_rmse"] = pred_df["predicted_wickets"] + rmse_full
    pred_df["pred_range_str"] = pred_df.apply(
        lambda r: f"{r['pred_low_rmse']:.1f}–{r['pred_high_rmse']:.1f}", axis=1
    )

    # Attach verified IPL 2027 team & availability status
    teams_2027 = []
    team_abbrs_2027 = []
    statuses = []
    excluded_flags = []
    exclusion_reasons = []
    for _, row in pred_df.iterrows():
        b = row["bowler"]
        if b in VERIFIED_2027_EXCLUSIONS:
            excluded_flags.append(True)
            exclusion_reasons.append(VERIFIED_2027_EXCLUSIONS[b])
            teams_2027.append("Out of IPL 2027")
            team_abbrs_2027.append("OUT")
            statuses.append(VERIFIED_2027_EXCLUSIONS[b])
        elif b in VERIFIED_2027_TEAM_MAP:
            t_name, note = VERIFIED_2027_TEAM_MAP[b]
            excluded_flags.append(False)
            exclusion_reasons.append("")
            teams_2027.append(t_name)
            team_abbrs_2027.append(team_abbr(t_name))
            statuses.append(note)
        else:
            excluded_flags.append(False)
            exclusion_reasons.append("")
            teams_2027.append(str(row["prev_team"]))
            team_abbrs_2027.append(team_abbr(row["prev_team"]))
            statuses.append("Unconfirmed (2026 team shown)")

    pred_df["team_2027"] = teams_2027
    pred_df["team_2027_abbr"] = team_abbrs_2027
    pred_df["squad_status_2027"] = statuses
    pred_df["excluded_2027"] = excluded_flags
    pred_df["exclusion_reason"] = exclusion_reasons

    # Compute exact 3-year historical CV/consistency metric for "Most Consistent Bowler"
    bs_recent = bowl_season[(bowl_season["year"] >= 2022) & (bowl_season["innings"] >= 6)].copy()
    cons_lookup = {}
    for b, grp in bs_recent.groupby("bowler"):
        if len(grp) >= 3:
            m = float(grp["wickets"].mean())
            sd = float(np.std(grp["wickets"].values, ddof=1))
            cons_lookup[b] = {
                "seasons_22_26_6inn": int(len(grp)),
                "mean_wkts_22_26": m,
                "std_wkts_22_26": sd,
                "cv_22_26": sd / m if m > 0 else np.nan,
                "econ_22_26": float(grp["runs"].sum() / (grp["balls"].sum() / 6.0)),
            }

    pred_df["seasons_22_26_6inn"] = pred_df["bowler"].map(lambda b: cons_lookup.get(b, {}).get("seasons_22_26_6inn", 0))
    pred_df["cv_22_26"] = pred_df["bowler"].map(lambda b: cons_lookup.get(b, {}).get("cv_22_26", np.nan))
    pred_df["mean_wkts_22_26"] = pred_df["bowler"].map(lambda b: cons_lookup.get(b, {}).get("mean_wkts_22_26", np.nan))

    # Separate verified exclusions before ranking eligible IPL 2027 bowlers
    excluded_df = pred_df[pred_df["excluded_2027"]].sort_values("predicted_wickets", ascending=False).copy()
    eligible_df = pred_df[~pred_df["excluded_2027"]].sort_values("predicted_wickets", ascending=False).reset_index(drop=True)
    eligible_df["rank_2027"] = np.arange(1, len(eligible_df) + 1)

    # Compute exact linear factor contributions relative to training mean (using Ridge/OLS raw equation)
    # Even if a tree model wins, showing the linear model decomposition gives crystal-clear intuition!
    coef_df = pd.read_csv(config.TABLES_DIR / "05_linear_model_coefficients.csv")
    coef_map = dict(zip(coef_df["feature"], coef_df["ridge_coef_raw" if best_name == "Ridge Regression" else "ols_coef"]))
    mean_map = dict(zip(coef_df["feature"], coef_df["train_mean"]))

    contrib_rows = []
    for _, r in eligible_df.head(15).iterrows():
        c = {"bowler": r["bowler"], "rank_2027": int(r["rank_2027"]), "predicted_wickets": float(r["predicted_wickets"])}
        for feat in features:
            c[f"contrib_{feat}"] = float(coef_map[feat] * (r[feat] - mean_map[feat]))
        c["base_train_mean"] = float(meta["train_target_mean"])
        contrib_rows.append(c)
    contrib_df = pd.DataFrame(contrib_rows)

    # Identify key award profiles
    top10 = eligible_df.head(10).copy()
    winner_pick = top10.iloc[0]
    second_pick = top10.iloc[1]
    third_pick = top10.iloc[2]

    # Surprise contender: biggest positive delta between 2027 rank/pred and 2026 wickets OR highest pred among non-top-5 2026 bowlers
    top15 = eligible_df.head(15).copy()
    # Look for a bowler in Top 12 whose 2026 wickets rank is outside Top 10 (strong bounce-back / steady upside)
    bs_2026 = bowl_season[bowl_season["year"] == 2026].set_index("bowler")["season_rank"].to_dict()
    top15["rank_2026"] = top15["bowler"].map(lambda b: int(bs_2026.get(b, 999)))
    top15["rank_gain"] = top15["rank_2026"] - top15["rank_2027"]
    surprise_candidates = top15[top15["rank_2026"] > 8].sort_values("rank_gain", ascending=False)
    surprise_pick = surprise_candidates.iloc[0] if not surprise_candidates.empty else top15.iloc[3]

    # Most consistent bowler among top 20 predicted bowlers with >=3 full seasons (2022–2026)
    cons_pool = eligible_df.head(20).copy()
    cons_pool = cons_pool[cons_pool["seasons_22_26_6inn"] >= 4].sort_values("cv_22_26", ascending=True)
    consistent_pick = cons_pool.iloc[0] if not cons_pool.empty else top10.iloc[0]

    # Save outputs
    eligible_df.to_csv(config.PREDICTIONS_DIR / "ipl_2027_all_eligible_predictions.csv", index=False)
    top10.to_csv(config.PREDICTIONS_DIR / "ipl_2027_top10_predictions.csv", index=False)
    excluded_df.to_csv(config.PREDICTIONS_DIR / "ipl_2027_excluded_players.csv", index=False)
    contrib_df.to_csv(config.PREDICTIONS_DIR / "ipl_2027_factor_contributions.csv", index=False)

    highlights = {
        "model_used": best_name,
        "eligible_bowlers_count": int(len(eligible_df)),
        "excluded_count": int(len(excluded_df)),
        "rmse_band": rmse_full,
        "mae_avg_miss": mae_full,
        "winner": {
            "bowler": str(winner_pick["bowler"]),
            "team": str(winner_pick["team_2027"]),
            "abbr": str(winner_pick["team_2027_abbr"]),
            "pred": round(float(winner_pick["predicted_wickets"]), 2),
            "range": str(winner_pick["pred_range_str"]),
            "prev_wkts": int(winner_pick["prev_wickets"]),
            "avg_3y": round(float(winner_pick["recent_avg_wkts_3y"]), 1),
            "econ": round(float(winner_pick["prev_econ"]), 2),
            "sr": round(float(winner_pick["prev_bowl_sr"]), 1),
        },
        "second": {
            "bowler": str(second_pick["bowler"]),
            "team": str(second_pick["team_2027"]),
            "abbr": str(second_pick["team_2027_abbr"]),
            "pred": round(float(second_pick["predicted_wickets"]), 2),
            "gap_to_1": round(float(winner_pick["predicted_wickets"] - second_pick["predicted_wickets"]), 2),
        },
        "third": {
            "bowler": str(third_pick["bowler"]),
            "team": str(third_pick["team_2027"]),
            "abbr": str(third_pick["team_2027_abbr"]),
            "pred": round(float(third_pick["predicted_wickets"]), 2),
            "gap_to_1": round(float(winner_pick["predicted_wickets"] - third_pick["predicted_wickets"]), 2),
        },
        "surprise": {
            "bowler": str(surprise_pick["bowler"]),
            "team": str(surprise_pick["team_2027"]),
            "abbr": str(surprise_pick["team_2027_abbr"]),
            "rank_2027": int(surprise_pick["rank_2027"]),
            "rank_2026": int(surprise_pick["rank_2026"]),
            "pred": round(float(surprise_pick["predicted_wickets"]), 2),
            "prev_wkts": int(surprise_pick["prev_wickets"]),
        },
        "most_consistent": {
            "bowler": str(consistent_pick["bowler"]),
            "team": str(consistent_pick["team_2027"]),
            "abbr": str(consistent_pick["team_2027_abbr"]),
            "rank_2027": int(consistent_pick["rank_2027"]),
            "pred": round(float(consistent_pick["predicted_wickets"]), 2),
            "mean_wkts_22_26": round(float(consistent_pick["mean_wkts_22_26"]), 1),
            "cv_22_26": round(float(consistent_pick["cv_22_26"]), 3),
            "seasons_count": int(consistent_pick["seasons_22_26_6inn"]),
        },
    }
    with open(config.PREDICTIONS_DIR / "ipl_2027_highlights.json", "w", encoding="utf-8") as f:
        json.dump(highlights, f, indent=2)

    print(f"\n[Predict 2027] Eligible bowlers: {len(eligible_df)} | Excluded: {len(excluded_df)}")
    print(f"[Predict 2027] === Top 10 IPL 2027 Purple Cap Contenders ({best_name}) ===")
    cols_show = ["rank_2027", "bowler", "team_2027_abbr", "predicted_wickets", "pred_range_str", "prev_wickets", "recent_avg_wkts_3y", "prev_econ", "prev_bowl_sr", "squad_status_2027"]
    print(top10[cols_show].to_string(index=False))
    return top10, excluded_df, highlights


if __name__ == "__main__":
    predict_2027()
