"""Shared configuration for the IPL 2027 Orange Cap Prediction project."""

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
OUTPUTS_DIR = ROOT_DIR / "outputs"
TABLES_DIR = OUTPUTS_DIR / "tables"
CHARTS_DIR = OUTPUTS_DIR / "charts"
MPL_DIR = ROOT_DIR / ".mplconfig"

MATCHES_CSV = DATA_DIR / "matches.csv"
DELIVERIES_CSV = DATA_DIR / "deliveries.csv"
REPORT_PATH = ROOT_DIR / "REPORT.md"

for _d in (TABLES_DIR, CHARTS_DIR, MPL_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Ensure matplotlib has a writable config/cache directory (avoids permission errors)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_DIR))

# Consistent franchise name mapping (historical rebrands -> modern franchise name)
TEAM_NAME_MAP = {
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Rising Pune Supergiants": "Rising Pune Supergiant",
    "Deccan Chargers": "Sunrisers Hyderabad",
}

# Clean colour palette inspired by IPL Orange Cap theme
ORANGE_PRIMARY = "#FF6B00"
ORANGE_DARK = "#C44D00"
NAVY = "#1B2A4A"
SLATE = "#4A607A"
TEAL = "#1F9D8F"
GOLD = "#F2B705"
LIGHT_BG = "#FAFBFD"
GRID_COLOR = "#DDE3EC"
