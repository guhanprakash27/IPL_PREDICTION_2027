"""Central configuration and single source of truth for the IPL 2027 Purple Cap project."""

from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
CHARTS_DIR = OUTPUTS_DIR / "charts"
TABLES_DIR = OUTPUTS_DIR / "tables"
PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
MPL_CONFIG_DIR = PROJECT_ROOT / ".mplconfig"

RAW_CSV_PATH = DATA_RAW_DIR / "IPL.csv"
REPORT_PDF_PATH = OUTPUTS_DIR / "IPL_2027_Purple_Cap_Prediction_Report.pdf"
REPORT_MD_PATH = PROJECT_ROOT / "REPORT.md"

for _d in (
    DATA_RAW_DIR,
    DATA_PROCESSED_DIR,
    MODELS_DIR,
    CHARTS_DIR,
    TABLES_DIR,
    PREDICTIONS_DIR,
    NOTEBOOKS_DIR,
    MPL_CONFIG_DIR,
):
    _d.mkdir(parents=True, exist_ok=True)

# Ensure matplotlib always has a writable config/cache directory
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG_DIR))

# ---------------------------------------------------------------------------
# Analytical & modeling settings
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
TARGET_SEASON = 2027
LATEST_HISTORICAL_SEASON = 2026
FIRST_SEASON = 2008

# Minimum innings bowled in the prior season (T-1) to be included in
# modeling / prediction rows (strictly pre-season eligibility filter!)
MIN_PREV_INNINGS = 3
MIN_PREV_OVERS = 6.0

# Walk-forward chronological validation window (matches Orange Cap design + earlier seasons available)
WALK_FORWARD_START_YEAR = 2019  # predicts 2019..2026 using only <= T-1
WALK_FORWARD_PRIMARY_START_YEAR = 2022  # 2022..2026 recent-era blind test summary
HIGH_SCORING_ERA_START = 2023  # Impact Player / high-scoring era

# ---------------------------------------------------------------------------
# Canonical franchise entity resolution (historical names -> current names)
# ---------------------------------------------------------------------------
TEAM_NAME_MAP: dict[str, str] = {
    "Delhi Daredevils": "Delhi Capitals",
    "Delhi Capitals": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Punjab Kings": "Punjab Kings",
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Royal Challengers Bengaluru": "Royal Challengers Bengaluru",
    "Rising Pune Supergiants": "Rising Pune Supergiant",
    "Rising Pune Supergiant": "Rising Pune Supergiant",
    "Deccan Chargers": "Sunrisers Hyderabad",
    "Sunrisers Hyderabad": "Sunrisers Hyderabad",
    "Gujarat Lions": "Gujarat Lions",
    "Gujarat Titans": "Gujarat Titans",
    "Pune Warriors": "Pune Warriors",
    "Kochi Tuskers Kerala": "Kochi Tuskers Kerala",
    "Chennai Super Kings": "Chennai Super Kings",
    "Mumbai Indians": "Mumbai Indians",
    "Kolkata Knight Riders": "Kolkata Knight Riders",
    "Rajasthan Royals": "Rajasthan Royals",
    "Lucknow Super Giants": "Lucknow Super Giants",
}

TEAM_ABBR_MAP: dict[str, str] = {
    "Chennai Super Kings": "CSK",
    "Mumbai Indians": "MI",
    "Royal Challengers Bengaluru": "RCB",
    "Kolkata Knight Riders": "KKR",
    "Sunrisers Hyderabad": "SRH",
    "Delhi Capitals": "DC",
    "Punjab Kings": "PBKS",
    "Rajasthan Royals": "RR",
    "Gujarat Titans": "GT",
    "Lucknow Super Giants": "LSG",
    "Rising Pune Supergiant": "RPS",
    "Gujarat Lions": "GL",
    "Pune Warriors": "PW",
    "Kochi Tuskers Kerala": "KTK",
}

# ---------------------------------------------------------------------------
# Official cricket dismissal rules: wickets credited strictly to the bowler
# ---------------------------------------------------------------------------
BOWLER_CREDITED_DISMISSALS = {
    "bowled",
    "caught",
    "caught and bowled",
    "lbw",
    "stumped",
    "hit wicket",
}

NON_BOWLER_DISMISSALS = {
    "run out",
    "retired hurt",
    "retired out",
    "obstructing the field",
    "handled the ball",
    "timed out",
}

# ---------------------------------------------------------------------------
# Premium Visual Design Palette (Dark Navy + Royal Purple + Clean Whites)
# ---------------------------------------------------------------------------
NAVY_DARK = "#0F1E36"
NAVY = "#182C4E"
NAVY_LIGHT = "#2B4670"
PURPLE_PRIMARY = "#6D28D9"
PURPLE_ACCENT = "#7C3AED"
PURPLE_SOFT = "#EDE9FE"
PURPLE_BRIGHT = "#8B5CF6"
PURPLE_DEEP = "#4C1D95"
TEAL_ACCENT = "#0D9488"
AMBER_ACCENT = "#D97706"
SLATE_DARK = "#1E293B"
SLATE_MID = "#475569"
SLATE_LIGHT = "#64748B"
BORDER_LIGHT = "#CBD5E1"
BG_CARD = "#F8FAFC"
BG_TINT = "#F5F3FF"
WHITE = "#FFFFFF"

REPORT_DATE_LABEL = "December 30, 2026 (post Dec 16, 2026 IPL 2027 Mini-Auction)"
