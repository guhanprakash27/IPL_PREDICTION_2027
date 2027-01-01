"""Shared cricket domain rules and bowling aggregation utilities (single source of truth)."""

from __future__ import annotations

import numpy as np
import pandas as pd

import config


def canonicalize_team(name: object) -> str:
    """Map historical franchise names to canonical modern franchise names."""
    if pd.isna(name):
        return "Unknown"
    s = str(name).strip()
    return config.TEAM_NAME_MAP.get(s, s)


def team_abbr(name: object) -> str:
    """Return short franchise abbreviation (e.g., GT, RCB, MI)."""
    canon = canonicalize_team(name)
    return config.TEAM_ABBR_MAP.get(canon, canon)


def format_overs(balls: int | float) -> str:
    """Format legal balls count into standard cricket overs notation (e.g. 24 -> '4.0', 22 -> '3.4')."""
    b = int(round(balls))
    return f"{b // 6}.{b % 6}"


def balls_to_overs_float(balls: pd.Series | np.ndarray | float) -> pd.Series | np.ndarray | float:
    """Convert legal ball count to fractional overs (balls / 6.0) for rate math."""
    return balls / 6.0


def phase_label(over_num: pd.Series) -> pd.Series:
    """Map 0-indexed IPL over (0..19) to Powerplay (1-6), Middle (7-15), Death (16-20)."""
    return np.where(
        over_num <= 5,
        "Powerplay (1-6)",
        np.where(over_num <= 14, "Middle (7-15)", "Death (16-20)"),
    )


def safe_div(num: pd.Series | float, den: pd.Series | float, fill: float = np.nan):
    """Elementwise division returning `fill` wherever denominator is 0 or NaN."""
    if isinstance(num, pd.Series) or isinstance(den, pd.Series):
        n = pd.Series(num, dtype=float)
        d = pd.Series(den, dtype=float)
        out = pd.Series(fill, index=n.index, dtype=float)
        mask = d.notna() & (d != 0) & n.notna()
        out.loc[mask] = n.loc[mask] / d.loc[mask]
        return out
    if den is None or pd.isna(den) or den == 0 or pd.isna(num):
        return fill
    return float(num) / float(den)


def compute_bowling_rates(df: pd.DataFrame) -> pd.DataFrame:
    """Add official bowling rate metrics (overs_float, econ, bowl_avg, bowl_sr, dot_pct, wkts_per_inn, etc.)."""
    out = df.copy()
    out["overs_float"] = out["balls"] / 6.0
    out["econ"] = safe_div(out["runs"], out["overs_float"], fill=np.nan)
    out["bowl_avg"] = safe_div(out["runs"], out["wickets"], fill=np.nan)
    out["bowl_sr"] = safe_div(out["balls"], out["wickets"], fill=np.nan)
    out["dot_pct"] = safe_div(out["dots"] * 100.0, out["balls"], fill=np.nan)
    out["boundary_runs_pct"] = safe_div(
        (out["fours"] * 4.0 + out["sixes"] * 6.0) * 100.0,
        out["runs"],
        fill=np.nan,
    )
    out["extras_per_over"] = safe_div(out["wides"] + out["noballs"], out["overs_float"], fill=np.nan)
    if "innings" in out.columns:
        out["wkts_per_inn"] = safe_div(out["wickets"], out["innings"], fill=np.nan)
        out["balls_per_inn"] = safe_div(out["balls"], out["innings"], fill=np.nan)
        out["runs_per_inn"] = safe_div(out["runs"], out["innings"], fill=np.nan)
        out["maidens_per_inn"] = safe_div(out["maidens"], out["innings"], fill=np.nan) if "maidens" in out.columns else np.nan
    return out


def format_best_figures(row: pd.Series) -> str:
    """Format best bowling figures as W/R."""
    return f"{int(row['best_wkts'])}/{int(row['best_runs'])}"


def compute_best_figures_per_group(bowl_inn: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    """Return best bowling figures (highest wickets, then lowest runs conceded) per group."""
    ranked = bowl_inn.sort_values(
        group_cols + ["wickets", "runs", "balls"],
        ascending=[True] * len(group_cols) + [False, True, False],
    )
    best = ranked.groupby(group_cols, as_index=False).first()
    best = best[group_cols + ["wickets", "runs", "balls", "match_id", "batting_team"]].rename(
        columns={
            "wickets": "best_wkts",
            "runs": "best_runs",
            "balls": "best_balls",
            "match_id": "best_match_id",
            "batting_team": "best_opponent",
        }
    )
    best["best_figures"] = best.apply(format_best_figures, axis=1)
    return best
