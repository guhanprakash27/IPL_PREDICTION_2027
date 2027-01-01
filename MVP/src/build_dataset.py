"""
build_dataset.py
================
Creates and validates the verified, cleaned datasets for the
IPL All-Time Best MVP Analysis (2008-2026).

Outputs:
  - data/ipl_mvp_winners_2008_2026_raw.csv    (with source URLs & data notes)
  - data/ipl_mvp_winners_2008_2026_clean.csv  (standardized, analysis-ready)
  - data/ipl_season_context_2008_2026.csv     (league scoring env & cap benchmarks)

Note: Missing/unverified historical values are explicitly stored as NaN/blank,
never fabricated. The 2008-2012 pre-points era and 2026 milestone-bonus rule
are explicitly flagged so MVP points are never compared unfairly across regimes.
"""

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"


def overs_to_balls(overs_str):
    """Convert cricket overs notation (e.g., '54.1' -> 325 balls) to integer balls."""
    if pd.isna(overs_str) or overs_str == "" or float(overs_str) == 0.0:
        return 0
    s = str(overs_str)
    if "." in s:
        whole, rem = s.split(".")
        return int(whole) * 6 + int(rem)
    return int(s) * 6


def build_raw_mvp_records():
    """Return list of dicts for all 19 official IPL MVP / Player of the Tournament winners."""
    records = [
        {
            "season": 2008,
            "player": "Shane Watson",
            "team": "Rajasthan Royals",
            "team_short": "RR",
            "primary_role": "All-Rounder",
            "is_wicketkeeper": False,
            "matches": 15,
            "bat_innings": 15,
            "not_outs": 5,
            "runs": 472,
            "balls_faced": 311,
            "bat_avg": 47.20,
            "strike_rate": 151.77,
            "fours": 47,
            "sixes": 19,
            "fifties": 4,
            "hundreds": 0,
            "highest_score": "76*",
            "overs": 54.1,
            "balls_bowled": 325,
            "runs_conceded": 383,
            "wickets": 17,
            "bowl_avg": 22.53,
            "economy": 7.07,
            "bowl_sr": 19.12,
            "best_bowling": "3/10",
            "dot_balls_bowled": 166,
            "catches": 2,
            "run_outs": np.nan,
            "stumpings": 0,
            "official_mvp_points": np.nan,
            "mvp_points_system": "Pre-points (Man of the Tournament)",
            "team_result": "Champion",
            "team_matches": 16,
            "player_of_match_awards": np.nan,
            "source_urls": (
                "https://www.iplt20players.com/ | "
                "https://www.iplstats.com.in/ | "
                "https://www.mykhel.com/"
            ),
            "notes": (
                "Inaugural season; Man of the Tournament voted before 2013 MVP points era. "
                "Led league in dot balls bowled (166). Run-outs not uniformly archived."
            ),
        },
        {
            "season": 2009,
            "player": "Adam Gilchrist",
            "team": "Deccan Chargers",
            "team_short": "DC",
            "primary_role": "Wicketkeeper-Batter",
            "is_wicketkeeper": True,
            "matches": 16,
            "bat_innings": 16,
            "not_outs": 0,
            "runs": 495,
            "balls_faced": 325,
            "bat_avg": 30.94,
            "strike_rate": 152.31,
            "fours": 54,
            "sixes": 29,
            "fifties": 3,
            "hundreds": 0,
            "highest_score": "85",
            "overs": 0.0,
            "balls_bowled": 0,
            "runs_conceded": 0,
            "wickets": 0,
            "bowl_avg": np.nan,
            "economy": np.nan,
            "bowl_sr": np.nan,
            "best_bowling": "DNB",
            "dot_balls_bowled": 0,
            "catches": 10,
            "run_outs": np.nan,
            "stumpings": 8,
            "official_mvp_points": np.nan,
            "mvp_points_system": "Pre-points (Man of the Tournament)",
            "team_result": "Champion",
            "team_matches": 16,
            "player_of_match_awards": np.nan,
            "source_urls": (
                "https://www.iplt20.com/ | "
                "https://www.iplt20stats.com/ | "
                "https://www.iplt20players.com/"
            ),
            "notes": (
                "Held in South Africa (lower scoring conditions). Captained Deccan Chargers to title. "
                "Most sixes (29) and 18 WK dismissals (10 catches + 8 stumpings)."
            ),
        },
        {
            "season": 2010,
            "player": "Sachin Tendulkar",
            "team": "Mumbai Indians",
            "team_short": "MI",
            "primary_role": "Batter",
            "is_wicketkeeper": False,
            "matches": 15,
            "bat_innings": 15,
            "not_outs": 2,
            "runs": 618,
            "balls_faced": 466,
            "bat_avg": 47.54,
            "strike_rate": 132.62,
            "fours": 86,
            "sixes": 3,
            "fifties": 5,
            "hundreds": 0,
            "highest_score": "89*",
            "overs": 0.0,
            "balls_bowled": 0,
            "runs_conceded": 0,
            "wickets": 0,
            "bowl_avg": np.nan,
            "economy": np.nan,
            "bowl_sr": np.nan,
            "best_bowling": "DNB",
            "dot_balls_bowled": 0,
            "catches": 3,
            "run_outs": 0,
            "stumpings": 0,
            "official_mvp_points": np.nan,
            "mvp_points_system": "Pre-points (Man of the Tournament)",
            "team_result": "Runner-up",
            "team_matches": 16,
            "player_of_match_awards": np.nan,
            "source_urls": (
                "https://www.ipl-stats.com/ | "
                "https://www.cricwindow.com/ | "
                "https://www.mykhel.com/"
            ),
            "notes": (
                "Orange Cap winner (618 runs) and captain of finalists MI. "
                "Hit 86 fours with only 3 sixes; classic anchor-dominance season."
            ),
        },
        {
            "season": 2011,
            "player": "Chris Gayle",
            "team": "Royal Challengers Bangalore",
            "team_short": "RCB",
            "primary_role": "Batter / Part-time Bowler",
            "is_wicketkeeper": False,
            "matches": 12,
            "bat_innings": 12,
            "not_outs": 3,
            "runs": 608,
            "balls_faced": 332,
            "bat_avg": 67.56,
            "strike_rate": 183.13,
            "fours": 56,
            "sixes": 44,
            "fifties": 3,
            "hundreds": 2,
            "highest_score": "107",
            "overs": 36.0,
            "balls_bowled": 216,
            "runs_conceded": 244,
            "wickets": 8,
            "bowl_avg": 30.50,
            "economy": 6.78,
            "bowl_sr": 27.00,
            "best_bowling": "3/21",
            "dot_balls_bowled": np.nan,
            "catches": 2,
            "run_outs": np.nan,
            "stumpings": 0,
            "official_mvp_points": np.nan,
            "mvp_points_system": "Pre-points (Man of the Tournament)",
            "team_result": "Runner-up",
            "team_matches": 16,
            "player_of_match_awards": np.nan,
            "source_urls": (
                "https://www.iplt20.com/ | "
                "https://www.iplt20stats.com/ | "
                "https://www.iplt20players.com/"
            ),
            "notes": (
                "Joined mid-season as replacement; played only 12 matches yet won Orange Cap (608 runs) "
                "and added 8 wickets at 6.78 economy. Bowling dot balls not reliably archived."
            ),
        },
        {
            "season": 2012,
            "player": "Sunil Narine",
            "team": "Kolkata Knight Riders",
            "team_short": "KKR",
            "primary_role": "Bowler",
            "is_wicketkeeper": False,
            "matches": 15,
            "bat_innings": 4,
            "not_outs": np.nan,
            "runs": 9,
            "balls_faced": np.nan,
            "bat_avg": np.nan,
            "strike_rate": np.nan,
            "fours": 0,
            "sixes": 0,
            "fifties": 0,
            "hundreds": 0,
            "highest_score": "9*",
            "overs": 59.1,
            "balls_bowled": 355,
            "runs_conceded": 325,
            "wickets": 24,
            "bowl_avg": 13.54,
            "economy": 5.49,
            "bowl_sr": 14.79,
            "best_bowling": "5/19",
            "dot_balls_bowled": 169,
            "catches": 0,
            "run_outs": np.nan,
            "stumpings": 0,
            "official_mvp_points": np.nan,
            "mvp_points_system": "Pre-points (Man of the Tournament)",
            "team_result": "Champion",
            "team_matches": 18,
            "player_of_match_awards": np.nan,
            "source_urls": (
                "https://www.iplt20.com/ | "
                "https://www.iplt20players.com/ | "
                "https://cricketstudio.ai/"
            ),
            "notes": (
                "Debut season; specialist mystery spinner who powered KKR's maiden title. "
                "5.49 economy across 59.1 overs is extraordinary. Batting sample negligible (9 runs, 0 boundaries)."
            ),
        },
        {
            "season": 2013,
            "player": "Shane Watson",
            "team": "Rajasthan Royals",
            "team_short": "RR",
            "primary_role": "All-Rounder",
            "is_wicketkeeper": False,
            "matches": 16,
            "bat_innings": 16,
            "not_outs": 2,
            "runs": 543,
            "balls_faced": 380,
            "bat_avg": 38.79,
            "strike_rate": 142.89,
            "fours": 59,
            "sixes": 22,
            "fifties": 2,
            "hundreds": 1,
            "highest_score": "101",
            "overs": 41.4,
            "balls_bowled": 250,
            "runs_conceded": 298,
            "wickets": 13,
            "bowl_avg": 22.92,
            "economy": 7.15,
            "bowl_sr": 19.23,
            "best_bowling": "3/22",
            "dot_balls_bowled": 114,
            "catches": 6,
            "run_outs": np.nan,
            "stumpings": 0,
            "official_mvp_points": 386.0,
            "mvp_points_system": "Standard MVP (2013-2025)",
            "team_result": "Qualifier 2 (3rd)",
            "team_matches": 18,
            "player_of_match_awards": np.nan,
            "source_urls": (
                "https://www.iplt20players.com/ | "
                "https://www.iplt20stats.com/ | "
                "https://statz.ai/ | "
                "https://www.dream11.com/"
            ),
            "notes": (
                "First winner under the official points-based MVP system (386.0 pts). "
                "Note: 59*2.5+22*3.5+13*3.5+114*1+6*2.5 = 399.0; minor historical tracking variance vs reported 386.0."
            ),
        },
        {
            "season": 2014,
            "player": "Glenn Maxwell",
            "team": "Kings XI Punjab",
            "team_short": "KXIP",
            "primary_role": "Batter / Part-time Bowler",
            "is_wicketkeeper": False,
            "matches": 16,
            "bat_innings": 16,
            "not_outs": 0,
            "runs": 552,
            "balls_faced": 294,
            "bat_avg": 34.50,
            "strike_rate": 187.76,
            "fours": 48,
            "sixes": 36,
            "fifties": 4,
            "hundreds": 0,
            "highest_score": "95",
            "overs": 3.0,
            "balls_bowled": 18,
            "runs_conceded": 36,
            "wickets": 1,
            "bowl_avg": 36.00,
            "economy": 12.00,
            "bowl_sr": 18.00,
            "best_bowling": "1/4",
            "dot_balls_bowled": np.nan,
            "catches": 9,
            "run_outs": 1,
            "stumpings": 0,
            "official_mvp_points": 286.0,
            "mvp_points_system": "Standard MVP (2013-2025)",
            "team_result": "Runner-up",
            "team_matches": 17,
            "player_of_match_awards": np.nan,
            "source_urls": (
                "https://www.ipl-stats.com/ | "
                "https://www.cricket.com.au/ | "
                "https://www.iplt20players.com/ | "
                "https://www.dream11.com/"
            ),
            "notes": (
                "Explosive middle-order run for finalists KXIP; tournament-high 36 sixes. "
                "Exact bowling dot balls across his minimal 3 overs not reliably archived."
            ),
        },
        {
            "season": 2015,
            "player": "Andre Russell",
            "team": "Kolkata Knight Riders",
            "team_short": "KKR",
            "primary_role": "All-Rounder",
            "is_wicketkeeper": False,
            "matches": 13,
            "bat_innings": 11,
            "not_outs": 2,
            "runs": 326,
            "balls_faced": 169,
            "bat_avg": 36.22,
            "strike_rate": 192.90,
            "fours": 35,
            "sixes": 19,
            "fifties": 3,
            "hundreds": 0,
            "highest_score": "66",
            "overs": 40.4,
            "balls_bowled": 244,
            "runs_conceded": 324,
            "wickets": 14,
            "bowl_avg": 23.14,
            "economy": 7.97,
            "bowl_sr": 17.43,
            "best_bowling": "3/32",
            "dot_balls_bowled": 99,
            "catches": 6,
            "run_outs": 0,
            "stumpings": 0,
            "official_mvp_points": 312.0,
            "mvp_points_system": "Standard MVP (2013-2025)",
            "team_result": "Group Stage (5th)",
            "team_matches": 13,
            "player_of_match_awards": np.nan,
            "source_urls": (
                "https://www.advancecricket.com/ | "
                "https://www.iplt20players.com/ | "
                "https://statz.ai/ | "
                "https://www.dream11.com/"
            ),
            "notes": (
                "Only MVP winner alongside Archer (2020) and Russell (2019) whose team missed playoffs. "
                "Reconstructed MVP from 35 4s, 19 6s, 14 wkts, 99 dots, 6 catches = 317.0 vs reported 312.0."
            ),
        },
        {
            "season": 2016,
            "player": "Virat Kohli",
            "team": "Royal Challengers Bangalore",
            "team_short": "RCB",
            "primary_role": "Batter",
            "is_wicketkeeper": False,
            "matches": 16,
            "bat_innings": 16,
            "not_outs": 4,
            "runs": 973,
            "balls_faced": 640,
            "bat_avg": 81.08,
            "strike_rate": 152.03,
            "fours": 83,
            "sixes": 38,
            "fifties": 7,
            "hundreds": 4,
            "highest_score": "113",
            "overs": 0.0,
            "balls_bowled": 0,
            "runs_conceded": 0,
            "wickets": 0,
            "bowl_avg": np.nan,
            "economy": np.nan,
            "bowl_sr": np.nan,
            "best_bowling": "DNB",
            "dot_balls_bowled": 0,
            "catches": 6,
            "run_outs": 1,
            "stumpings": 0,
            "official_mvp_points": 356.5,
            "mvp_points_system": "Standard MVP (2013-2025)",
            "team_result": "Runner-up",
            "team_matches": 16,
            "player_of_match_awards": np.nan,
            "source_urls": (
                "https://www.mykhel.com/ | "
                "https://www.iplt20players.com/ | "
                "https://statz.ai/ | "
                "https://www.dream11.com/"
            ),
            "notes": (
                "All-time single-season IPL run record (973 runs, 4 centuries, 7 fifties, avg 81.08). "
                "Formula check: 83*2.5+38*3.5+6*2.5+1*1 = 356.5 (exact match)."
            ),
        },
        {
            "season": 2017,
            "player": "Ben Stokes",
            "team": "Rising Pune Supergiant",
            "team_short": "RPS",
            "primary_role": "All-Rounder",
            "is_wicketkeeper": False,
            "matches": 12,
            "bat_innings": 11,
            "not_outs": 1,
            "runs": 316,
            "balls_faced": 221,
            "bat_avg": 31.60,
            "strike_rate": 142.99,
            "fours": 22,
            "sixes": 15,
            "fifties": 1,
            "hundreds": 1,
            "highest_score": "103*",
            "overs": 44.0,
            "balls_bowled": 264,
            "runs_conceded": 316,
            "wickets": 12,
            "bowl_avg": 26.33,
            "economy": 7.18,
            "bowl_sr": 22.00,
            "best_bowling": "3/18",
            "dot_balls_bowled": 116,
            "catches": 5,
            "run_outs": 1,
            "stumpings": 0,
            "official_mvp_points": 279.0,
            "mvp_points_system": "Standard MVP (2013-2025)",
            "team_result": "Runner-up",
            "team_matches": 16,
            "player_of_match_awards": 3,
            "source_urls": (
                "https://www.iplt20.com/ | "
                "https://www.advancecricket.com/ | "
                "https://statz.ai/ | "
                "https://www.dream11.com/"
            ),
            "notes": (
                "Missed playoffs due to England duty (played only 12 of RPS's 16 matches) yet still won MVP. "
                "Formula check: 22*2.5+15*3.5+12*3.5+116*1+5*2.5+1*1 = 279.0 (exact match)."
            ),
        },
        {
            "season": 2018,
            "player": "Sunil Narine",
            "team": "Kolkata Knight Riders",
            "team_short": "KKR",
            "primary_role": "All-Rounder",
            "is_wicketkeeper": False,
            "matches": 16,
            "bat_innings": 16,
            "not_outs": 0,
            "runs": 357,
            "balls_faced": 188,
            "bat_avg": 22.31,
            "strike_rate": 189.89,
            "fours": 40,
            "sixes": 23,
            "fifties": 2,
            "hundreds": 0,
            "highest_score": "75",
            "overs": 61.0,
            "balls_bowled": 366,
            "runs_conceded": 467,
            "wickets": 17,
            "bowl_avg": 27.47,
            "economy": 7.66,
            "bowl_sr": 21.53,
            "best_bowling": "3/18",
            "dot_balls_bowled": 137,
            "catches": 1,
            "run_outs": 0,
            "stumpings": 0,
            "official_mvp_points": 379.5,
            "mvp_points_system": "Standard MVP (2013-2025)",
            "team_result": "Qualifier 2 (3rd)",
            "team_matches": 16,
            "player_of_match_awards": np.nan,
            "source_urls": (
                "https://www.iplt20.com/ | "
                "https://www.mykhel.com/ | "
                "https://www.indiatvnews.com/ | "
                "https://www.dream11.com/"
            ),
            "notes": (
                "Second MVP award; breakout pinch-hitter opener (SR 189.89) + full-quota spinner (61 overs). "
                "Formula check: 40*2.5+23*3.5+17*3.5+137*1+1*2.5 = 379.5 (exact match)."
            ),
        },
        {
            "season": 2019,
            "player": "Andre Russell",
            "team": "Kolkata Knight Riders",
            "team_short": "KKR",
            "primary_role": "All-Rounder",
            "is_wicketkeeper": False,
            "matches": 14,
            "bat_innings": 13,
            "not_outs": 4,
            "runs": 510,
            "balls_faced": 249,
            "bat_avg": 56.67,
            "strike_rate": 204.82,
            "fours": 31,
            "sixes": 52,
            "fifties": 4,
            "hundreds": 0,
            "highest_score": "80*",
            "overs": 31.0,
            "balls_bowled": 186,
            "runs_conceded": 296,
            "wickets": 11,
            "bowl_avg": 26.91,
            "economy": 9.55,
            "bowl_sr": 16.91,
            "best_bowling": "NA",
            "dot_balls_bowled": 61,
            "catches": 4,
            "run_outs": 0,
            "stumpings": 0,
            "official_mvp_points": 369.0,
            "mvp_points_system": "Standard MVP (2013-2025)",
            "team_result": "Group Stage (5th)",
            "team_matches": 14,
            "player_of_match_awards": 4,
            "source_urls": (
                "https://www.kkr.in/ | "
                "https://www.advancecricket.com/ | "
                "https://www.dream11.com/"
            ),
            "notes": (
                "Historic finishing season: 510 runs at SR 204.82, 52 sixes (season high), 11 wickets. "
                "Formula check: 31*2.5+52*3.5+11*3.5+61*1+4*2.5 = 369.0 (exact match)."
            ),
        },
        {
            "season": 2020,
            "player": "Jofra Archer",
            "team": "Rajasthan Royals",
            "team_short": "RR",
            "primary_role": "Bowler",
            "is_wicketkeeper": False,
            "matches": 14,
            "bat_innings": 10,
            "not_outs": 4,
            "runs": 113,
            "balls_faced": 63,
            "bat_avg": 18.83,
            "strike_rate": 179.37,
            "fours": 5,
            "sixes": 10,
            "fifties": 0,
            "hundreds": 0,
            "highest_score": "27*",
            "overs": 55.4,
            "balls_bowled": 334,
            "runs_conceded": 365,
            "wickets": 20,
            "bowl_avg": 18.25,
            "economy": 6.56,
            "bowl_sr": 16.70,
            "best_bowling": "3/19",
            "dot_balls_bowled": 175,
            "catches": 5,
            "run_outs": np.nan,
            "stumpings": 0,
            "official_mvp_points": 307.0,
            "mvp_points_system": "Standard MVP (2013-2025)",
            "team_result": "Group Stage (8th)",
            "team_matches": 14,
            "player_of_match_awards": np.nan,
            "source_urls": (
                "https://www.iplt20.com/ | "
                "https://sussexcricket.co.uk/ | "
                "https://www.standard.co.uk/ | "
                "https://www.dream11.com/"
            ),
            "notes": (
                "UAE season; won MVP despite RR finishing 8th (last). "
                "Formula check: 5*2.5+10*3.5+20*3.5+175*1+5*2.5 = 305.0 (sources cite 305-307)."
            ),
        },
        {
            "season": 2021,
            "player": "Harshal Patel",
            "team": "Royal Challengers Bangalore",
            "team_short": "RCB",
            "primary_role": "Bowler",
            "is_wicketkeeper": False,
            "matches": 15,
            "bat_innings": 8,
            "not_outs": 4,
            "runs": 59,
            "balls_faced": 46,
            "bat_avg": 14.75,
            "strike_rate": 128.26,
            "fours": 6,
            "sixes": 2,
            "fifties": 0,
            "hundreds": 0,
            "highest_score": "31",
            "overs": 56.2,
            "balls_bowled": 338,
            "runs_conceded": 459,
            "wickets": 32,
            "bowl_avg": 14.34,
            "economy": 8.15,
            "bowl_sr": 10.56,
            "best_bowling": "5/27",
            "dot_balls_bowled": 122,
            "catches": 3,
            "run_outs": np.nan,
            "stumpings": 0,
            "official_mvp_points": 264.5,
            "mvp_points_system": "Standard MVP (2013-2025)",
            "team_result": "Eliminator (4th)",
            "team_matches": 15,
            "player_of_match_awards": np.nan,
            "source_urls": (
                "https://www.iplt20.com/ | "
                "https://www.indiatvnews.com/ | "
                "https://www.business-standard.com/ | "
                "https://www.dream11.com/"
            ),
            "notes": (
                "First uncapped player to win MVP. Equaled all-time single-season wicket record (32, Purple Cap) "
                "with SR 10.56 and a hat-trick vs MI. Formula check: 6*2.5+2*3.5+32*3.5+122*1+3*2.5 = 263.5."
            ),
        },
        {
            "season": 2022,
            "player": "Jos Buttler",
            "team": "Rajasthan Royals",
            "team_short": "RR",
            "primary_role": "Batter",
            "is_wicketkeeper": False,
            "matches": 17,
            "bat_innings": 17,
            "not_outs": 2,
            "runs": 863,
            "balls_faced": 579,
            "bat_avg": 57.53,
            "strike_rate": 149.05,
            "fours": 83,
            "sixes": 45,
            "fifties": 4,
            "hundreds": 4,
            "highest_score": "116",
            "overs": 0.0,
            "balls_bowled": 0,
            "runs_conceded": 0,
            "wickets": 0,
            "bowl_avg": np.nan,
            "economy": np.nan,
            "bowl_sr": np.nan,
            "best_bowling": "DNB",
            "dot_balls_bowled": 0,
            "catches": 9,
            "run_outs": 0,
            "stumpings": 0,
            "official_mvp_points": 387.0,
            "mvp_points_system": "Standard MVP (2013-2025)",
            "team_result": "Runner-up",
            "team_matches": 17,
            "player_of_match_awards": np.nan,
            "source_urls": (
                "https://www.iplt20.com/ | "
                "https://www.mykhel.com/ | "
                "https://www.ipl-stats.com/ | "
                "https://www.dream11.com/"
            ),
            "notes": (
                "Orange Cap winner (863 runs); tied Kohli's record of 4 centuries in a season. "
                "Formula check: 83*2.5+45*3.5+9*2.5 = 387.5 (minor 0.5 rounding difference vs 387.0)."
            ),
        },
        {
            "season": 2023,
            "player": "Shubman Gill",
            "team": "Gujarat Titans",
            "team_short": "GT",
            "primary_role": "Batter",
            "is_wicketkeeper": False,
            "matches": 17,
            "bat_innings": 17,
            "not_outs": 2,
            "runs": 890,
            "balls_faced": 564,
            "bat_avg": 59.33,
            "strike_rate": 157.80,
            "fours": 85,
            "sixes": 33,
            "fifties": 4,
            "hundreds": 3,
            "highest_score": "129",
            "overs": 0.0,
            "balls_bowled": 0,
            "runs_conceded": 0,
            "wickets": 0,
            "bowl_avg": np.nan,
            "economy": np.nan,
            "bowl_sr": np.nan,
            "best_bowling": "DNB",
            "dot_balls_bowled": 0,
            "catches": 6,
            "run_outs": 0,
            "stumpings": 0,
            "official_mvp_points": 343.0,
            "mvp_points_system": "Standard MVP (2013-2025)",
            "team_result": "Runner-up",
            "team_matches": 17,
            "player_of_match_awards": np.nan,
            "source_urls": (
                "https://scroll.in/ | "
                "https://www.ipl-stats.com/ | "
                "https://www.iplt20players.com/ | "
                "https://www.dream11.com/"
            ),
            "notes": (
                "2nd-highest single-season run tally ever (890 runs, Orange Cap), incl. 129 in Qualifier 2. "
                "Impact Player rule debuted in 2023. Formula check: 85*2.5+33*3.5+6*2.5 = 343.0 (exact match)."
            ),
        },
        {
            "season": 2024,
            "player": "Sunil Narine",
            "team": "Kolkata Knight Riders",
            "team_short": "KKR",
            "primary_role": "All-Rounder",
            "is_wicketkeeper": False,
            "matches": 15,
            "bat_innings": 14,
            "not_outs": 0,
            "runs": 488,
            "balls_faced": 270,
            "bat_avg": 34.86,
            "strike_rate": 180.74,
            "fours": 50,
            "sixes": 33,
            "fifties": 3,
            "hundreds": 1,
            "highest_score": "109",
            "overs": 55.0,
            "balls_bowled": 330,
            "runs_conceded": 368,
            "wickets": 17,
            "bowl_avg": 21.65,
            "economy": 6.69,
            "bowl_sr": 19.41,
            "best_bowling": "2/22",
            "dot_balls_bowled": 135,
            "catches": 8,
            "run_outs": 1,
            "stumpings": 0,
            "official_mvp_points": 450.0,
            "mvp_points_system": "Standard MVP (2013-2025)",
            "team_result": "Champion",
            "team_matches": 15,
            "player_of_match_awards": np.nan,
            "source_urls": (
                "https://www.iplt20.com/ | "
                "https://www.iplt20players.com/ | "
                "https://statz.ai/ | "
                "https://www.crictracker.com/ | "
                "https://www.indiatoday.in/"
            ),
            "notes": (
                "Record 3rd MVP award; highest reported standard-era MVP points (450.0 per CricTracker/Dream11/MyKhel; "
                "note India Today cited 431.5). Bowled at 6.69 economy in a record 9.67 RPO season! "
                "Formula check w/ 135 dots & 8 catches: 455.0 (+1 RO = 456.0), minor variance across trackers."
            ),
        },
        {
            "season": 2025,
            "player": "Suryakumar Yadav",
            "team": "Mumbai Indians",
            "team_short": "MI",
            "primary_role": "Batter",
            "is_wicketkeeper": False,
            "matches": 16,
            "bat_innings": 16,
            "not_outs": 5,
            "runs": 717,
            "balls_faced": 427,
            "bat_avg": 65.18,
            "strike_rate": 167.92,
            "fours": 69,
            "sixes": 38,
            "fifties": 5,
            "hundreds": 0,
            "highest_score": "73*",
            "overs": 0.0,
            "balls_bowled": 0,
            "runs_conceded": 0,
            "wickets": 0,
            "bowl_avg": np.nan,
            "economy": np.nan,
            "bowl_sr": np.nan,
            "best_bowling": "DNB",
            "dot_balls_bowled": 0,
            "catches": 6,
            "run_outs": 0,
            "stumpings": 0,
            "official_mvp_points": 320.5,
            "mvp_points_system": "Standard MVP (2013-2025)",
            "team_result": "Qualifier 2 (3rd)",
            "team_matches": 16,
            "player_of_match_awards": np.nan,
            "source_urls": (
                "https://www.mumbaiindians.com/ | "
                "https://www.iplt20players.com/ | "
                "https://statz.ai/ | "
                "https://www.insidesport.in/"
            ),
            "notes": (
                "Edged Orange Cap winner Sai Sudharsan (759 runs, 311.0 pts) on MVP points (320.5). "
                "Formula check: 69*2.5+38*3.5+6*2.5 = 320.5 (exact match)."
            ),
        },
        {
            "season": 2026,
            "player": "Vaibhav Sooryavanshi",
            "team": "Rajasthan Royals",
            "team_short": "RR",
            "primary_role": "Batter",
            "is_wicketkeeper": False,
            "matches": 16,
            "bat_innings": 16,
            "not_outs": 0,
            "runs": 776,
            "balls_faced": 327,
            "bat_avg": 48.50,
            "strike_rate": 237.31,
            "fours": 63,
            "sixes": 72,
            "fifties": 5,
            "hundreds": 1,
            "highest_score": "103",
            "overs": 0.0,
            "balls_bowled": 0,
            "runs_conceded": 0,
            "wickets": 0,
            "bowl_avg": np.nan,
            "economy": np.nan,
            "bowl_sr": np.nan,
            "best_bowling": "DNB",
            "dot_balls_bowled": 0,
            "catches": 2,
            "run_outs": 0,
            "stumpings": 0,
            "official_mvp_points": 436.5,
            "mvp_points_system": "Milestone-Bonus MVP (2026)",
            "team_result": "Qualifier 2 (3rd)",
            "team_matches": 16,
            "player_of_match_awards": np.nan,
            "source_urls": (
                "https://www.iplt20.com/ | "
                "https://www.rajasthanroyals.com/ | "
                "https://www.icc-cricket.com/ | "
                "https://www.business-standard.com/ | "
                "https://crex.com/"
            ),
            "notes": (
                "15-year-old prodigy swept 5 awards (Orange Cap, MVP, Emerging Player, Super Striker, Super Sixes). "
                "Record 72 sixes & 237.31 SR. IMPORTANT: 2026 added milestone bonuses (+3/50, +7/100); "
                "436.5 = 63*2.5+72*3.5+5*3+1*7+2*2.5 (pre-2026 formula equivalent = 414.5)."
            ),
        },
    ]
    return pd.DataFrame(records)


def build_season_context():
    """Season-level IPL benchmarks for fair era normalization & dominance measurement."""
    rows = [
        # season, avg_rpo, avg_innings_score, orange_cap_player, orange_cap_runs, purple_cap_player, purple_cap_wkts, num_teams, impact_player_era, mvp_era
        (2008, 7.70, 155, "Shaun Marsh", 616, "Sohail Tanvir", 22, 8, False, "Pre-Points (2008-2012)"),
        (2009, 7.46, 150, "Matthew Hayden", 572, "RP Singh", 23, 8, False, "Pre-Points (2008-2012)"),
        (2010, 7.95, 160, "Sachin Tendulkar", 618, "Pragyan Ojha", 21, 8, False, "Pre-Points (2008-2012)"),
        (2011, 7.75, 155, "Chris Gayle", 608, "Lasith Malinga", 28, 10, False, "Pre-Points (2008-2012)"),
        (2012, 7.82, 156, "Chris Gayle", 733, "Morne Morkel", 25, 9, False, "Pre-Points (2008-2012)"),
        (2013, 7.68, 148, "Michael Hussey", 733, "Dwayne Bravo", 32, 9, False, "Standard MVP (2013-2025)"),
        (2014, 7.85, 157, "Robin Uthappa", 660, "Mohit Sharma", 23, 8, False, "Standard MVP (2013-2025)"),
        (2015, 8.10, 162, "David Warner", 562, "Dwayne Bravo", 26, 8, False, "Standard MVP (2013-2025)"),
        (2016, 8.25, 165, "Virat Kohli", 973, "Bhuvneshwar Kumar", 23, 8, False, "Standard MVP (2013-2025)"),
        (2017, 8.20, 164, "David Warner", 641, "Bhuvneshwar Kumar", 26, 8, False, "Standard MVP (2013-2025)"),
        (2018, 8.65, 173, "Kane Williamson", 735, "Andrew Tye", 24, 8, False, "Standard MVP (2013-2025)"),
        (2019, 8.55, 171, "David Warner", 692, "Imran Tahir", 26, 8, False, "Standard MVP (2013-2025)"),
        (2020, 8.15, 163, "KL Rahul", 670, "Kagiso Rabada", 30, 8, False, "Standard MVP (2013-2025)"),
        (2021, 8.14, 163, "Ruturaj Gaikwad", 635, "Harshal Patel", 32, 8, False, "Standard MVP (2013-2025)"),
        (2022, 8.54, 171, "Jos Buttler", 863, "Yuzvendra Chahal", 27, 10, False, "Standard MVP (2013-2025)"),
        (2023, 8.99, 181, "Shubman Gill", 890, "Mohammed Shami", 28, 10, True, "Standard MVP (2013-2025)"),
        (2024, 9.67, 184, "Virat Kohli", 741, "Harshal Patel", 24, 10, True, "Standard MVP (2013-2025)"),
        (2025, 9.80, 186, "Sai Sudharsan", 759, "Prasidh Krishna", 25, 10, True, "Standard MVP (2013-2025)"),
        (2026, 9.87, 188, "Vaibhav Sooryavanshi", 776, "Kagiso Rabada", 29, 10, True, "Milestone-Bonus MVP (2026)"),
    ]
    df = pd.DataFrame(
        rows,
        columns=[
            "season",
            "season_avg_rpo",
            "season_avg_innings_score",
            "orange_cap_player",
            "orange_cap_runs",
            "purple_cap_player",
            "purple_cap_wkts",
            "num_teams",
            "impact_player_era",
            "mvp_era",
        ],
    )
    # Implied league average batting strike rate (runs per 100 balls = RPO * 100 / 6)
    df["season_avg_sr"] = (df["season_avg_rpo"] * 100.0 / 6.0).round(2)
    return df


def validate_and_clean(raw_df, ctx_df):
    """Validate arithmetic consistency and produce analysis-ready clean CSV."""
    df = raw_df.copy()

    # Validate row count & fixed 19-season window
    assert len(df) == 19, f"Expected 19 rows, got {len(df)}"
    assert list(df["season"]) == list(range(2008, 2027)), "Seasons must be 2008-2026 consecutively"

    # Cross-check derived cricket metrics
    checks = []
    for _, row in df.iterrows():
        season = row["season"]
        player = row["player"]
        # Batting SR check
        if pd.notna(row["balls_faced"]) and row["balls_faced"] > 0:
            calc_sr = row["runs"] / row["balls_faced"] * 100.0
            diff = abs(calc_sr - row["strike_rate"])
            if diff > 0.25:
                checks.append(f"[SR] {season} {player}: calc={calc_sr:.2f}, stored={row['strike_rate']:.2f}")
        # Bowling economy check
        if row["balls_bowled"] > 0:
            calc_econ = row["runs_conceded"] / (row["balls_bowled"] / 6.0)
            diff = abs(calc_econ - row["economy"])
            if diff > 0.15:
                checks.append(f"[ECON] {season} {player}: calc={calc_econ:.2f}, stored={row['economy']:.2f}")
            calc_bavg = row["runs_conceded"] / row["wickets"]
            if abs(calc_bavg - row["bowl_avg"]) > 0.2:
                checks.append(f"[BAVG] {season} {player}: calc={calc_bavg:.2f}, stored={row['bowl_avg']:.2f}")
            calc_bsr = row["balls_bowled"] / row["wickets"]
            if abs(calc_bsr - row["bowl_sr"]) > 0.2:
                checks.append(f"[BSR] {season} {player}: calc={calc_bsr:.2f}, stored={row['bowl_sr']:.2f}")
        # Overs->balls consistency
        if row["balls_bowled"] > 0:
            assert overs_to_balls(row["overs"]) == int(row["balls_bowled"]), (
                f"Overs mismatch for {season} {player}"
            )

    if checks:
        print("Validation warnings:")
        for c in checks:
            print("  ", c)
    else:
        print("All arithmetic validations passed cleanly!")

    # Merge season context
    clean = df.merge(ctx_df, on="season", how="left")

    # Add clean helper columns (without altering raw stats)
    clean["won_orange_cap"] = clean["runs"] == clean["orange_cap_runs"]
    clean["won_purple_cap"] = clean["wickets"] == clean["purple_cap_wkts"]
    clean["total_fielding_dismissals"] = (
        clean["catches"].fillna(0) + clean["stumpings"].fillna(0)
    ).astype(int)
    clean["boundary_runs"] = clean["fours"].fillna(0) * 4 + clean["sixes"].fillna(0) * 6
    clean["boundary_pct"] = np.where(
        clean["runs"] > 0, (clean["boundary_runs"] / clean["runs"] * 100.0).round(2), 0.0
    )
    clean["runs_per_match"] = (clean["runs"] / clean["matches"]).round(2)
    clean["wkts_per_match"] = (clean["wickets"] / clean["matches"]).round(2)
    clean["overs_decimal"] = (clean["balls_bowled"] / 6.0).round(2)
    clean["dot_ball_pct_bowled"] = np.where(
        (clean["balls_bowled"] > 0) & clean["dot_balls_bowled"].notna(),
        (clean["dot_balls_bowled"] / clean["balls_bowled"] * 100.0).round(2),
        np.nan,
    )
    # Reconstructed standardized 2013-2025 formula MVP points (for transparency / apples-to-apples comparison!)
    # Formula: 2.5*4s + 3.5*6s + 3.5*Wkts + 1.0*DotsBowled + 2.5*(Catches+Stumpings) + 1.0*RunOuts
    clean["reconstructed_std_mvp_pts"] = (
        2.5 * clean["fours"].fillna(0)
        + 3.5 * clean["sixes"].fillna(0)
        + 3.5 * clean["wickets"].fillna(0)
        + 1.0 * clean["dot_balls_bowled"].fillna(0)
        + 2.5 * (clean["catches"].fillna(0) + clean["stumpings"].fillna(0))
        + 1.0 * clean["run_outs"].fillna(0)
    ).round(1)

    return clean


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    raw_df = build_raw_mvp_records()
    ctx_df = build_season_context()
    clean_df = validate_and_clean(raw_df, ctx_df)

    raw_path = DATA_DIR / "ipl_mvp_winners_2008_2026_raw.csv"
    clean_path = DATA_DIR / "ipl_mvp_winners_2008_2026_clean.csv"
    ctx_path = DATA_DIR / "ipl_season_context_2008_2026.csv"

    raw_df.to_csv(raw_path, index=False)
    clean_df.to_csv(clean_path, index=False)
    ctx_df.to_csv(ctx_path, index=False)

    print(f"Saved: {raw_path} ({len(raw_df)} rows)")
    print(f"Saved: {clean_path} ({len(clean_df)} rows, {len(clean_df.columns)} cols)")
    print(f"Saved: {ctx_path} ({len(ctx_df)} rows)")
    print("\nQuick Summary:")
    print(
        clean_df[
            [
                "season",
                "player",
                "team_short",
                "matches",
                "runs",
                "strike_rate",
                "wickets",
                "economy",
                "official_mvp_points",
                "reconstructed_std_mvp_pts",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
