"""Stage 3: Comprehensive IPL Bowling Exploratory Data Analysis (2008–2026)."""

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
    compute_best_figures_per_group,
    compute_bowling_rates,
    format_overs,
    team_abbr,
)


def run_eda() -> dict:
    """Compute all historical bowling EDA tables (2008–2026) and save to outputs/tables/."""
    bowl_inn = pd.read_csv(config.DATA_PROCESSED_DIR / "bowler_innings.csv")
    bowl_season = pd.read_csv(config.DATA_PROCESSED_DIR / "bowler_seasons.csv")
    season_env = pd.read_csv(config.DATA_PROCESSED_DIR / "season_environment.csv")
    phase_overall = pd.read_csv(config.DATA_PROCESSED_DIR / "phase_overall.csv")
    phase_season = pd.read_csv(config.DATA_PROCESSED_DIR / "phase_season.csv")
    dismissal_counts = pd.read_csv(config.DATA_PROCESSED_DIR / "dismissal_counts.csv")

    print("[EDA] Running comprehensive IPL bowling analysis (2008–2026) ...")

    # 1. All-time Purple Cap winners (official tie-breaker: wickets desc, econ asc, bowl_avg asc)
    purple_winners = bowl_season[bowl_season["season_rank"] == 1].sort_values("year").copy()
    runners_up = bowl_season[bowl_season["season_rank"] == 2].sort_values("year")[
        ["year", "bowler", "wickets", "econ"]
    ].rename(columns={"bowler": "runner_up", "wickets": "runner_up_wickets", "econ": "runner_up_econ"})
    purple_cap = purple_winners.merge(runners_up, on="year", how="left")
    purple_cap["team_abbr"] = purple_cap["team"].map(team_abbr)
    purple_cap["win_margin"] = purple_cap["wickets"] - purple_cap["runner_up_wickets"]
    purple_cap["overs_str"] = purple_cap["balls"].map(format_overs)
    pc_cols = [
        "year", "bowler", "team", "team_abbr", "matches", "innings", "overs_str",
        "runs", "wickets", "bowl_avg", "econ", "bowl_sr", "dot_pct", "maidens",
        "wkts_3plus", "wkts_4plus", "wkts_5plus", "best_figures",
        "runner_up", "runner_up_wickets", "win_margin", "death_share", "pp_share", "mid_share",
        "top_inn_wkt_share",
    ]
    purple_cap[pc_cols].to_csv(config.TABLES_DIR / "02_purple_cap_winners.csv", index=False)

    # Count Purple Caps per bowler
    cap_counts = purple_cap.groupby("bowler", as_index=False)["year"].count().rename(columns={"year": "purple_caps"})

    # 2. All-time IPL highest wicket-takers
    career = (
        bowl_season.groupby("bowler", as_index=False)
        .agg(
            seasons=("year", "nunique"),
            matches=("matches", "sum"),
            innings=("innings", "sum"),
            runs=("runs", "sum"),
            balls=("balls", "sum"),
            wickets=("wickets", "sum"),
            maidens=("maidens", "sum"),
            dots=("dots", "sum"),
            fours=("fours", "sum"),
            sixes=("sixes", "sum"),
            wides=("wides", "sum"),
            noballs=("noballs", "sum"),
            wkts_3plus=("wkts_3plus", "sum"),
            wkts_4plus=("wkts_4plus", "sum"),
            wkts_5plus=("wkts_5plus", "sum"),
        )
    )
    career_best = compute_best_figures_per_group(bowl_inn, ["bowler"])
    career = career.merge(career_best[["bowler", "best_figures"]], on="bowler", how="left")
    career = career.merge(cap_counts, on="bowler", how="left")
    career["purple_caps"] = career["purple_caps"].fillna(0).astype(int)
    career = compute_bowling_rates(career)
    career["overs_str"] = career["balls"].map(format_overs)
    career = career.sort_values(["wickets", "econ", "bowl_avg"], ascending=[False, True, True]).reset_index(drop=True)
    career["rank"] = np.arange(1, len(career) + 1)
    career.to_csv(config.TABLES_DIR / "02_all_time_wicket_takers.csv", index=False)

    # 3. Era comparison (2008–2022 vs 2023–2026 Impact Player / high-scoring era)
    era_rows = []
    for label, mask in [
        ("2008–2022 (15 seasons)", season_env["year"] <= config.HIGH_SCORING_ERA_START - 1),
        ("2023–2026 (4 seasons)", season_env["year"] >= config.HIGH_SCORING_ERA_START),
    ]:
        sub = season_env[mask]
        tot_balls = sub["total_balls"].sum()
        tot_runs = sub["total_runs_bowler"].sum()
        tot_wkts = sub["total_bowler_wkts"].sum()
        tot_dots = sub["total_dots"].sum()
        tot_fours = sub["total_fours"].sum()
        tot_sixes = sub["total_sixes"].sum()
        tot_matches = sub["matches"].sum()
        era_rows.append(
            {
                "era": label,
                "seasons": int(len(sub)),
                "matches": int(tot_matches),
                "avg_runs_match": float(sub["env_avg_runs_match"].mean()),
                "avg_wkts_match": float(sub["env_avg_wkts_match"].mean()),
                "league_econ": float(tot_runs / (tot_balls / 6.0)),
                "league_sr": float(tot_balls / tot_wkts),
                "league_avg": float(tot_runs / tot_wkts),
                "league_dot_pct": float(100.0 * tot_dots / tot_balls),
                "league_bdy_pct": float(100.0 * (tot_fours * 4 + tot_sixes * 6) / tot_runs),
                "sixes_per_match": float(tot_sixes / tot_matches),
            }
        )
    era_df = pd.DataFrame(era_rows)
    era_df.to_csv(config.TABLES_DIR / "02_era_comparison.csv", index=False)

    # 4. What separates Purple Cap winners (#1) from Contenders (#2-#10) and Other Regulars (#11+, >=6 inn)
    def _group_label(row: pd.Series) -> str:
        if row["season_rank"] == 1:
            return "Purple Cap (#1)"
        if row["season_rank"] <= 10:
            return "Contenders (#2–#10)"
        if row["innings"] >= 6:
            return "Other Regulars (#11+, ≥6 inn)"
        return "Occasional (<6 inn)"

    bs_grp = bowl_season.copy()
    bs_grp["group"] = bs_grp.apply(_group_label, axis=1)
    sep_order = ["Purple Cap (#1)", "Contenders (#2–#10)", "Other Regulars (#11+, ≥6 inn)"]
    sep_rows = []
    for grp in sep_order:
        sub = bs_grp[bs_grp["group"] == grp]
        sep_rows.append(
            {
                "group": grp,
                "player_seasons": int(len(sub)),
                "avg_wickets": float(sub["wickets"].mean()),
                "avg_innings": float(sub["innings"].mean()),
                "avg_overs": float(sub["overs_float"].mean()),
                "avg_wkts_per_inn": float(sub["wkts_per_inn"].mean()),
                "avg_econ": float(sub["econ"].mean()),
                "avg_bowl_avg": float(sub["bowl_avg"].replace([np.inf, -np.inf], np.nan).mean()),
                "avg_bowl_sr": float(sub["bowl_sr"].replace([np.inf, -np.inf], np.nan).mean()),
                "avg_dot_pct": float(sub["dot_pct"].mean()),
                "avg_maidens": float(sub["maidens"].mean()),
                "avg_3w_plus": float(sub["wkts_3plus"].mean()),
                "avg_death_share_pct": float(sub["death_share"].mean() * 100.0),
                "avg_pp_share_pct": float(sub["pp_share"].mean() * 100.0),
                "avg_mid_share_pct": float(sub["mid_share"].mean() * 100.0),
                "avg_top_inn_wkt_share_pct": float(sub["top_inn_wkt_share"].mean() * 100.0),
            }
        )
    sep_df = pd.DataFrame(sep_rows)
    sep_df.to_csv(config.TABLES_DIR / "02_winners_vs_contenders.csv", index=False)

    # 5. Season-wise average wickets per bowler (all & regulars >=6 inn)
    season_summary = (
        bowl_season.groupby("year", as_index=False)
        .agg(
            total_bowlers=("bowler", "nunique"),
            avg_wkts_all=("wickets", "mean"),
            median_wkts_all=("wickets", "median"),
            max_wkts=("wickets", "max"),
        )
    )
    reg_summary = (
        bowl_season[bowl_season["innings"] >= 6]
        .groupby("year", as_index=False)
        .agg(
            regular_bowlers=("bowler", "nunique"),
            avg_wkts_regular=("wickets", "mean"),
            avg_econ_regular=("econ", "mean"),
            avg_sr_regular=("bowl_sr", "mean"),
            avg_dot_pct_regular=("dot_pct", "mean"),
        )
    )
    season_full = season_env.merge(season_summary, on="year", how="left").merge(reg_summary, on="year", how="left")
    season_full.to_csv(config.TABLES_DIR / "02_season_trends.csv", index=False)

    # 6. Best bowling figures (Top 20 spells)
    best_spells = bowl_inn.sort_values(
        ["wickets", "runs", "balls"], ascending=[False, True, False]
    ).head(20).copy()
    best_spells["figures"] = best_spells.apply(lambda r: f"{int(r['wickets'])}/{int(r['runs'])}", axis=1)
    best_spells["overs_str"] = best_spells["balls"].map(format_overs)
    best_spells[
        ["year", "bowler", "bowling_team", "batting_team", "venue", "figures", "overs_str", "econ", "dots", "maidens"]
    ].to_csv(config.TABLES_DIR / "02_best_bowling_figures.csv", index=False)

    # 7. Team-wise wicket contribution
    team_wkts = (
        bowl_inn.groupby("bowling_team", as_index=False)
        .agg(
            matches=("match_id", "nunique"),
            seasons=("year", "nunique"),
            balls=("balls", "sum"),
            runs=("runs", "sum"),
            wickets=("wickets", "sum"),
            maidens=("maidens", "sum"),
            dots=("dots", "sum"),
            fours=("fours", "sum"),
            sixes=("sixes", "sum"),
            wides=("wides", "sum"),
            noballs=("noballs", "sum"),
        )
    )
    team_wkts = compute_bowling_rates(team_wkts)
    team_wkts["wkts_per_match"] = team_wkts["wickets"] / team_wkts["matches"]
    team_wkts["team_abbr"] = team_wkts["bowling_team"].map(team_abbr)
    team_wkts = team_wkts.sort_values("wickets", ascending=False).reset_index(drop=True)
    team_wkts.to_csv(config.TABLES_DIR / "02_team_wicket_contribution.csv", index=False)

    # 8. Multi-season consistency (min 5 seasons with >= 6 innings bowled)
    reg_seasons = bowl_season[bowl_season["innings"] >= 6].copy()
    consistency = (
        reg_seasons.groupby("bowler", as_index=False)
        .agg(
            seasons_6inn=("year", "nunique"),
            total_wkts=("wickets", "sum"),
            mean_wkts=("wickets", "mean"),
            std_wkts=("wickets", lambda s: float(np.std(s, ddof=1)) if len(s) > 1 else 0.0),
            mean_econ=("econ", "mean"),
            mean_sr=("bowl_sr", "mean"),
            mean_dot_pct=("dot_pct", "mean"),
            best_season_wkts=("wickets", "max"),
            worst_season_wkts=("wickets", "min"),
            top10_finishes=("season_rank", lambda s: int((s <= 10).sum())),
        )
    )
    consistency = consistency[consistency["seasons_6inn"] >= 5].copy()
    consistency["cv_wkts"] = consistency["std_wkts"] / consistency["mean_wkts"]
    consistency["consistency_score"] = consistency["mean_wkts"] / (1.0 + consistency["cv_wkts"])
    consistency = consistency.sort_values("mean_wkts", ascending=False).reset_index(drop=True)
    consistency.to_csv(config.TABLES_DIR / "02_bowler_consistency.csv", index=False)

    # 9. Recent 5-season landscape (2022–2026)
    rec = bowl_season[bowl_season["year"] >= 2022].copy()
    rec_totals = (
        rec.groupby("bowler", as_index=False)
        .agg(
            seasons_22_26=("year", "nunique"),
            matches=("matches", "sum"),
            innings=("innings", "sum"),
            balls=("balls", "sum"),
            runs=("runs", "sum"),
            wickets=("wickets", "sum"),
            maidens=("maidens", "sum"),
            dots=("dots", "sum"),
            fours=("fours", "sum"),
            sixes=("sixes", "sum"),
            wides=("wides", "sum"),
            noballs=("noballs", "sum"),
        )
    )
    rec_totals = compute_bowling_rates(rec_totals)

    # Compute OLS trend slope (wickets/year) over 2022–2026 for bowlers with >=2 seasons
    slopes = []
    for b, grp in rec.groupby("bowler"):
        if len(grp) >= 2:
            slope = float(np.polyfit(grp["year"].values, grp["wickets"].values, 1)[0])
        else:
            slope = 0.0
        latest_team = grp.sort_values("year").iloc[-1]["team"]
        slopes.append({"bowler": b, "wkts_trend_22_26": slope, "latest_team_2026": latest_team})
    rec_totals = rec_totals.merge(pd.DataFrame(slopes), on="bowler", how="left")
    rec_totals = rec_totals.sort_values("wickets", ascending=False).reset_index(drop=True)
    rec_totals.to_csv(config.TABLES_DIR / "02_recent_form_2022_2026.csv", index=False)

    # Pivot matrix for top 10 recent wicket-takers + 2026 Purple Cap winner
    w2026 = purple_cap.loc[purple_cap["year"] == 2026, "bowler"].iloc[0]
    top_recent = rec_totals.head(10)["bowler"].tolist()
    if w2026 not in top_recent:
        top_recent.append(w2026)
    rec_matrix = rec[rec["bowler"].isin(top_recent)].pivot(index="bowler", columns="year", values="wickets")
    rec_matrix = rec_matrix.reindex(top_recent)
    rec_matrix.to_csv(config.TABLES_DIR / "02_recent_wickets_matrix.csv")

    # 10. Save phase summaries & dismissals into outputs/tables
    phase_overall.to_csv(config.TABLES_DIR / "02_phase_overall.csv", index=False)
    phase_season.to_csv(config.TABLES_DIR / "02_phase_season.csv", index=False)
    dismissal_counts.to_csv(config.TABLES_DIR / "02_dismissal_counts.csv", index=False)

    # 11. Summary highlights JSON
    eda_highlights = {
        "total_seasons": int(season_env["year"].nunique()),
        "total_matches": int(season_env["matches"].sum()),
        "avg_purple_cap_wkts": round(float(purple_cap["wickets"].mean()), 2),
        "min_purple_cap_wkts": int(purple_cap["wickets"].min()),
        "max_purple_cap_wkts": int(purple_cap["wickets"].max()),
        "max_purple_cap_winner": str(purple_cap.sort_values("wickets", ascending=False).iloc[0]["bowler"]),
        "max_purple_cap_year": int(purple_cap.sort_values("wickets", ascending=False).iloc[0]["year"]),
        "purple_cap_2026_winner": str(w2026),
        "purple_cap_2026_wkts": int(purple_cap.loc[purple_cap["year"] == 2026, "wickets"].iloc[0]),
        "all_time_leader": str(career.iloc[0]["bowler"]),
        "all_time_leader_wkts": int(career.iloc[0]["wickets"]),
        "best_spell_bowler": str(best_spells.iloc[0]["bowler"]),
        "best_spell_figures": str(best_spells.iloc[0]["figures"]),
        "best_spell_year": int(best_spells.iloc[0]["year"]),
    }
    with open(config.TABLES_DIR / "02_eda_highlights.json", "w", encoding="utf-8") as f:
        json.dump(eda_highlights, f, indent=2)

    print(f"[EDA] Purple Cap avg: {eda_highlights['avg_purple_cap_wkts']} wkts (range {eda_highlights['min_purple_cap_wkts']}–{eda_highlights['max_purple_cap_wkts']})")
    print(f"[EDA] All-time leader: {eda_highlights['all_time_leader']} ({eda_highlights['all_time_leader_wkts']} wkts)")
    print(f"[EDA] 2026 Purple Cap: {eda_highlights['purple_cap_2026_winner']} ({eda_highlights['purple_cap_2026_wkts']} wkts)")
    return eda_highlights


if __name__ == "__main__":
    run_eda()
