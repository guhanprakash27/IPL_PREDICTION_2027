"""Stage 1: Defensive schema inspection and data quality audit for raw IPL.csv."""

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


def inspect_dataset(raw_path: Path = config.RAW_CSV_PATH) -> dict:
    """Audit raw IPL.csv schema, missingness, duplicates, entities, and bowling rules."""
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {raw_path}. Place IPL.csv in data/raw/."
        )

    print(f"[Inspect] Loading {raw_path} ...")
    df = pd.read_csv(raw_path, low_memory=False)
    print(f"[Inspect] Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")

    # Save column schema & null audit table
    col_rows = []
    for col in df.columns:
        s = df[col]
        n_null = int(s.isna().sum())
        pct_null = round(100.0 * n_null / len(df), 3)
        n_uniq = int(s.nunique(dropna=True))
        sample_vals = s.dropna().astype(str).unique()[:3].tolist()
        col_rows.append(
            {
                "column": col,
                "dtype": str(s.dtype),
                "non_null": int(s.notna().sum()),
                "null_count": n_null,
                "null_pct": pct_null,
                "unique_values": n_uniq,
                "sample_values": " | ".join(sample_vals),
            }
        )
    schema_df = pd.DataFrame(col_rows)
    schema_df.to_csv(config.TABLES_DIR / "01_raw_schema_audit.csv", index=False)

    # Duplicate checks
    full_dup_count = int(df.duplicated().sum())
    key_cols = [c for c in ["match_id", "innings", "over", "ball", "ball_no"] if c in df.columns]
    key_dup_count = int(df.duplicated(subset=key_cols).sum()) if key_cols else -1

    # Season / year audit
    seasons_by_year = (
        df.groupby("year")
        .agg(
            matches=("match_id", "nunique"),
            deliveries=("match_id", "size"),
            unique_bowlers=("bowler", "nunique"),
            season_labels=("season", lambda x: ", ".join(sorted(x.astype(str).unique()))),
        )
        .reset_index()
        .sort_values("year")
    )
    seasons_by_year.to_csv(config.TABLES_DIR / "01_seasons_audit.csv", index=False)

    # Check missing years between min and max
    years = sorted(seasons_by_year["year"].dropna().astype(int).tolist())
    missing_years = [y for y in range(min(years), max(years) + 1) if y not in years]

    # Franchise name audit
    raw_teams = sorted(
        set(df["bowling_team"].dropna().astype(str).unique())
        | set(df["batting_team"].dropna().astype(str).unique())
    )
    unmapped_teams = [t for t in raw_teams if t not in config.TEAM_NAME_MAP]

    # Check innings / super overs / match types / extra types / wicket kinds
    innings_dist = {str(k): int(v) for k, v in df["innings"].value_counts(dropna=False).sort_index().items()}
    match_types = {str(k): int(v) for k, v in df["match_type"].value_counts(dropna=False).items()} if "match_type" in df.columns else {}
    extra_types = {str(k): int(v) for k, v in df["extra_type"].value_counts(dropna=False).items()} if "extra_type" in df.columns else {}
    wicket_kinds = {str(k): int(v) for k, v in df["wicket_kind"].value_counts(dropna=False).items()} if "wicket_kind" in df.columns else {}

    # Cross-check bowler_wicket flag vs wicket_kind
    reg_df = df[df["innings"].isin([1, 2])].copy()
    wk_inferred = reg_df["wicket_kind"].astype(str).str.strip().str.lower().isin(
        config.BOWLER_CREDITED_DISMISSALS
    )
    bw_flag = pd.to_numeric(reg_df["bowler_wicket"], errors="coerce").fillna(0).astype(int) == 1
    mismatch_count = int((wk_inferred != bw_flag).sum())
    mismatch_breakdown = {}
    if mismatch_count > 0:
        mm = reg_df.loc[wk_inferred != bw_flag, ["wicket_kind", "bowler_wicket"]]
        mismatch_breakdown = (
            mm.fillna("NULL")
            .groupby(["wicket_kind", "bowler_wicket"])
            .size()
            .reset_index(name="count")
            .to_dict(orient="records")
        )

    # Check runs_bowler vs runs_batter + wides/noballs
    et_str = reg_df["extra_type"].fillna("").astype(str).str.lower()
    is_wide = et_str.str.contains("wide")
    is_noball = et_str.str.contains("noball")
    is_bye_lb = et_str.str.contains("bye") | et_str.str.contains("legbye")
    rb_sum = int(pd.to_numeric(reg_df["runs_bowler"], errors="coerce").fillna(0).sum())
    rt_sum = int(pd.to_numeric(reg_df["runs_total"], errors="coerce").fillna(0).sum())
    valid_ball_count = int(pd.to_numeric(reg_df["valid_ball"], errors="coerce").fillna(0).sum())
    wide_rows = int(is_wide.sum())
    wide_valid_balls = int((is_wide & (pd.to_numeric(reg_df["valid_ball"], errors="coerce").fillna(0) == 1)).sum())
    nb_rows = int(is_noball.sum())
    nb_valid_balls = int((is_noball & (pd.to_numeric(reg_df["valid_ball"], errors="coerce").fillna(0) == 1)).sum())

    # Check runs_not_boundary & boundary counts
    rnb = pd.to_numeric(reg_df["runs_not_boundary"], errors="coerce").fillna(0) if "runs_not_boundary" in reg_df.columns else pd.Series(0, index=reg_df.index)
    non_boundary_4_or_6 = int(((rnb == 1) & (reg_df["runs_batter"].isin([4, 6]))).sum())

    # Check potential inconsistent player names (same last token + whitespace / case variations)
    bowlers = sorted(df["bowler"].dropna().astype(str).unique())
    whitespace_issues = [b for b in bowlers if b != b.strip() or "  " in b]
    case_map: dict[str, list[str]] = {}
    for b in bowlers:
        case_map.setdefault(b.lower().strip(), []).append(b)
    case_dups = {k: v for k, v in case_map.items() if len(v) > 1}

    # Check bowler name variants (e.g., identical normalized surname + first initial)
    # Report suspicious pairs for manual audit (never silently merge distinct players!)
    norm_groups: dict[str, list[str]] = {}
    for b in bowlers:
        parts = b.replace(".", "").strip().split()
        if len(parts) >= 2:
            key = f"{parts[0][0].lower()}_{parts[-1].lower()}"
            norm_groups.setdefault(key, []).append(b)
    potential_name_variants = {
        k: v for k, v in norm_groups.items() if len(v) > 1
    }

    # Check match stages
    stages = {str(k): int(v) for k, v in df["stage"].value_counts(dropna=False).items()} if "stage" in df.columns else {}

    # Check 100% null columns
    all_null_cols = schema_df.loc[schema_df["null_pct"] == 100.0, "column"].tolist()
    zero_null_cols = int((schema_df["null_count"] == 0).sum())

    # Check super over deliveries & matches
    super_over_rows = int((df["innings"] > 2).sum())
    super_over_matches = int(df.loc[df["innings"] > 2, "match_id"].nunique())

    # Date range
    dates = pd.to_datetime(df["date"], errors="coerce")
    date_min = str(dates.min().date()) if dates.notna().any() else "unknown"
    date_max = str(dates.max().date()) if dates.notna().any() else "unknown"

    summary = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "matches": int(df["match_id"].nunique()),
        "date_min": date_min,
        "date_max": date_max,
        "years": years,
        "missing_years": missing_years,
        "unique_batters": int(df["batter"].nunique()),
        "unique_bowlers": int(len(bowlers)),
        "zero_null_columns": zero_null_cols,
        "all_null_columns": all_null_cols,
        "full_duplicate_rows": full_dup_count,
        "key_duplicate_rows": key_dup_count,
        "key_cols_checked": key_cols,
        "innings_distribution": innings_dist,
        "super_over_rows": super_over_rows,
        "super_over_matches": super_over_matches,
        "match_types": match_types,
        "stages": stages,
        "extra_types": extra_types,
        "wicket_kinds": wicket_kinds,
        "raw_teams": raw_teams,
        "unmapped_teams": unmapped_teams,
        "bowler_wicket_vs_kind_mismatches": mismatch_count,
        "mismatch_breakdown": mismatch_breakdown,
        "regular_runs_bowler_sum": rb_sum,
        "regular_runs_total_sum": rt_sum,
        "regular_valid_ball_sum": valid_ball_count,
        "wide_rows": wide_rows,
        "wide_marked_valid": wide_valid_balls,
        "noball_rows": nb_rows,
        "noball_marked_valid": nb_valid_balls,
        "non_boundary_4_or_6_rows": non_boundary_4_or_6,
        "bowler_whitespace_issues": whitespace_issues,
        "bowler_case_duplicates": case_dups,
        "potential_bowler_name_variants_count": len(potential_name_variants),
        "potential_bowler_name_variants_sample": dict(list(potential_name_variants.items())[:20]),
        "has_over_phase_support": bool("over" in df.columns),
        "has_balls_per_over_variation": {str(k): int(v) for k, v in df["balls_per_over"].value_counts(dropna=False).items()} if "balls_per_over" in df.columns else {},
        "has_method_col": {str(k): int(v) for k, v in df["method"].value_counts(dropna=False).items()} if "method" in df.columns else {},
        "missing_fields_note": [
            "No explicit player age, injury history, or bowling speed/pace-vs-spin classification column.",
            "No explicit pre-computed maidens column (computed directly from ball-by-ball overs!).",
            "No explicit IPL 2027 squad/retention/auction column (sourced externally from verified Dec 2026 mini-auction reports where accessible).",
        ],
    }

    with open(config.TABLES_DIR / "01_inspection_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Save bowling-specific raw sanity check
    print(f"[Inspect] Matches: {summary['matches']:,} | Seasons: {len(years)} ({min(years)}–{max(years)}) | Missing years: {missing_years}")
    print(f"[Inspect] Unique bowlers: {len(bowlers)} | Super-over rows: {super_over_rows} ({super_over_matches} matches)")
    print(f"[Inspect] Full dups: {full_dup_count} | Key dups ({key_cols}): {key_dup_count}")
    print(f"[Inspect] All-null cols: {all_null_cols} | Zero-null cols: {zero_null_cols}/{df.shape[1]}")
    print(f"[Inspect] Unmapped teams: {unmapped_teams}")
    print(f"[Inspect] bowler_wicket vs wicket_kind mismatches: {mismatch_count}")
    if mismatch_breakdown:
        print(f"[Inspect] Mismatch breakdown: {mismatch_breakdown[:5]}")
    print(f"[Inspect] Wides marked valid: {wide_valid_balls} | Noballs marked valid: {nb_valid_balls}")
    print(f"[Inspect] Potential bowler name variants (first-initial+last): {len(potential_name_variants)}")
    print(f"[Inspect] Non-boundary 4/6 rows: {non_boundary_4_or_6}")
    print(f"[Inspect] Saved schema audit to outputs/tables/01_raw_schema_audit.csv")
    return summary


if __name__ == "__main__":
    inspect_dataset()
