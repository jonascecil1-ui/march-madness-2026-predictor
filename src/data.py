"""
Load and merge all data sources into a single team-season DataFrame.
Each row represents one team in one tournament year.
"""

import pandas as pd
import numpy as np
from pathlib import Path

RAW = Path(__file__).parent.parent / "data" / "raw"


def load_teams() -> pd.DataFrame:
    """
    Merge all datasets on [YEAR, TEAM NO].
    Returns one row per team per year with all available features.
    """
    base = _load_barttorvik()
    others = [
        _load_evanmiya(),
        _load_538(),
        _load_ap_poll(),
        _load_heat_check(),
        _load_heat_check_tournament(),
    ]
    df = base
    for other in others:
        df = df.merge(other, on=["YEAR", "TEAM NO"], how="left")

    return df


def load_seed_results() -> pd.DataFrame:
    """
    Historical win rates by seed. Used as calibration anchors.
    Returns one row per seed (1-16) with per-round win rates.
    """
    df = pd.read_csv(RAW / "Seed Results.csv")

    # Compute conditional win rate for each round (given you reached it)
    df["r64_win_rate"] = df["R32"] / df["R64"]
    df["r32_win_rate"] = df["S16"] / df["R32"]
    df["s16_win_rate"] = df["E8"] / df["S16"]
    df["e8_win_rate"]  = df["F4"] / df["E8"]
    df["f4_win_rate"]  = df["F2"] / df["F4"]
    df["champ_rate"]   = df["CHAMP"] / df["R64"]

    df = df[["SEED", "r64_win_rate", "r32_win_rate", "s16_win_rate",
             "e8_win_rate", "f4_win_rate", "champ_rate", "WIN%"]]
    df = df.fillna(0)
    return df


# ── individual loaders ────────────────────────────────────────────────────────

def _load_barttorvik() -> pd.DataFrame:
    """
    Away-Neutral splits — the most relevant for tournament play on neutral courts.
    Barttorvik is the primary feature source; it covers the most years (2008–2025).
    """
    df = pd.read_csv(RAW / "Barttorvik Away-Neutral.csv")

    keep = {
        "YEAR":       "YEAR",
        "TEAM NO":    "TEAM NO",
        "TEAM":       "TEAM",
        "SEED":       "SEED",
        "ROUND":      "ROUND",
        "BADJ EM":    "bt_em",       # Adjusted efficiency margin (best single stat)
        "BADJ O":     "bt_o",        # Adjusted offensive efficiency
        "BADJ D":     "bt_d",        # Adjusted defensive efficiency
        "BARTHAG":    "bt_hag",      # Win probability vs average D1 team
        "EFG%":       "bt_efg",      # Effective FG% (offense)
        "EFG%D":      "bt_efgd",     # Effective FG% allowed (defense)
        "TOV%":       "bt_tov",      # Turnover rate (offense)
        "TOV%D":      "bt_tovd",     # Forced turnover rate (defense)
        "OREB%":      "bt_oreb",     # Offensive rebounding %
        "3PT%":       "bt_3pt",      # 3-point % (variance indicator)
        "3PT%D":      "bt_3ptd",     # 3-point % allowed
        "EXP":        "bt_exp",      # Team experience
        "TALENT":     "bt_talent",   # Recruiting talent composite
        "AVG HGT":    "bt_hgt",      # Average height
        "WAB":        "bt_wab",      # Wins above bubble
        "ELITE SOS":  "bt_sos",      # Strength of schedule vs elite teams
        "PPPO":       "bt_pppo",     # Points per possession (offense)
        "PPPD":       "bt_pppd",     # Points per possession allowed (defense)
        "RAW T":      "bt_tempo",    # Pace
        "FTR":        "bt_ftr",      # Free throw rate (offense)
        "FTRD":       "bt_ftrd",     # Free throw rate allowed (defense)
    }

    return df.rename(columns=keep)[list(keep.values())]


def _load_evanmiya() -> pd.DataFrame:
    df = pd.read_csv(RAW / "EvanMiya.csv")

    keep = {
        "YEAR":               "YEAR",
        "TEAM NO":            "TEAM NO",
        "O RATE":             "em_o",            # Offensive rating
        "D RATE":             "em_d",            # Defensive rating
        "RELATIVE RATING":    "em_rating",       # Overall relative strength
        "OPPONENT ADJUST":    "em_opp_adj",      # Opponent quality adjustment
        "PACE ADJUST":        "em_pace_adj",     # Pace adjustment factor
        "TRUE TEMPO":         "em_tempo",        # True possessions per 40 min
        "KILLSHOTS MARGIN":   "em_killshots",    # Big-play margin (niche edge)
    }

    return df.rename(columns=keep)[[c for c in keep.values() if c in df.rename(columns=keep).columns]]


def _load_538() -> pd.DataFrame:
    df = pd.read_csv(RAW / "538 Ratings.csv")

    keep = {
        "YEAR":         "YEAR",
        "TEAM NO":      "TEAM NO",
        "POWER RATING": "r538_power",
    }

    return df.rename(columns=keep)[list(keep.values())]


def _load_ap_poll() -> pd.DataFrame:
    """
    Weekly AP Poll data aggregated to one row per team per year.
    We capture: best rank, average rank, and weeks ranked.
    """
    df = pd.read_csv(RAW / "AP Poll Data.csv")

    # Only consider weeks where the team was actually ranked
    ranked = df[df["AP RANK"].notna() & (df["AP RANK"] > 0)].copy()

    agg = ranked.groupby(["YEAR", "TEAM NO"]).agg(
        ap_best_rank=("AP RANK", "min"),
        ap_avg_rank=("AP RANK", "mean"),
        ap_weeks_ranked=("AP RANK", "count"),
    ).reset_index()

    return agg


def _load_heat_check() -> pd.DataFrame:
    df = pd.read_csv(RAW / "Heat Check Ratings.csv")

    bool_cols = ["EASY DRAW", "TOUGH DRAW", "DARK HORSE", "UPSET ALERT", "CINDERELLA"]
    rename = {
        "YEAR":        "YEAR",
        "TEAM NO":     "TEAM NO",
        "EASY DRAW":   "hc_easy_draw",
        "TOUGH DRAW":  "hc_tough_draw",
        "DARK HORSE":  "hc_dark_horse",
        "UPSET ALERT": "hc_upset_alert",
        "CINDERELLA":  "hc_cinderella",
    }

    df = df.rename(columns=rename)[list(rename.values())]

    # Convert TRUE/FALSE strings to 0/1
    for col in ["hc_easy_draw", "hc_tough_draw", "hc_dark_horse", "hc_upset_alert", "hc_cinderella"]:
        df[col] = df[col].map(lambda x: 1 if str(x).upper() == "TRUE" else 0)

    return df


def _load_heat_check_tournament() -> pd.DataFrame:
    df = pd.read_csv(RAW / "Heat Check Tournament Index.csv")

    keep = {
        "YEAR":        "YEAR",
        "TEAM NO":     "TEAM NO",
        "POWER":       "hct_power",       # Tournament power rating
        "PATH":        "hct_path",        # Difficulty of bracket path
        "POOL VALUE":  "hct_pool_value",  # Expected fantasy pool value
        "POOL S-RANK": "hct_pool_srank",  # Pool value rank relative to seed
        "POWER-PATH":  "hct_power_path",  # Power minus path (over/undervalued)
    }

    df = df.rename(columns=keep)
    cols = [c for c in keep.values() if c in df.columns]
    return df[cols]
