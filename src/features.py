"""
Feature engineering for matchup prediction.

All features are computed from the perspective of (team_a vs team_b)
where team_a is always the higher seed (lower seed number = better ranking).

The core idea: for each stat, compute (team_a - team_b). A positive value
means team_a has the advantage in that dimension.
"""

import numpy as np
import pandas as pd


# Stats where we compute (team_a - team_b)
DIFF_FEATURES = [
    # Barttorvik neutral-court efficiency (most predictive)
    "bt_em",        # Efficiency margin — single best predictor
    "bt_hag",       # Win probability vs D1 average
    "bt_o",         # Offensive efficiency
    "bt_d",         # Defensive efficiency (lower = better defense, so diff inverted below)
    "bt_efg",       # Shooting efficiency (offense)
    "bt_efgd",      # Shooting efficiency allowed (defense — lower is better for defense)
    "bt_tov",       # Turnover rate (lower is better for offense)
    "bt_tovd",      # Forced turnovers (higher is better for defense)
    "bt_oreb",      # Offensive rebounding
    "bt_3pt",       # 3-point % (high = more variance, relevant for upsets)
    "bt_3ptd",      # 3-point % allowed
    "bt_exp",       # Team experience (underrated in March)
    "bt_talent",    # Recruiting talent
    "bt_hgt",       # Height advantage
    "bt_wab",       # Wins above bubble (schedule strength context)
    "bt_sos",       # Elite strength of schedule
    "bt_pppo",      # Points per possession (offense)
    "bt_pppd",      # Points per possession allowed (defense)
    "bt_tempo",     # Pace — mismatches matter
    "bt_ftr",       # Free throw rate (drawing fouls)
    "bt_ftrd",      # Free throws allowed rate

    # EvanMiya — independent rating system
    "em_o",         # Offensive rating
    "em_d",         # Defensive rating
    "em_rating",    # Overall relative rating
    "em_opp_adj",   # Opponent quality adjustment
    "em_tempo",     # True tempo
    # em_killshots excluded — 82% NaN across training data, adds noise not signal

    # 538 power rating — another independent signal
    "r538_power",

    # AP Poll — reflects national perception and consistency
    "ap_avg_rank",
    "ap_weeks_ranked",

    # Heat Check tournament metrics
    "hct_power",
    "hct_path",
    "hct_pool_value",
    "hct_power_path",
]

# Boolean flags included as raw values (not differences)
FLAG_FEATURES = [
    "hc_easy_draw",
    "hc_tough_draw",
    "hc_dark_horse",
    "hc_upset_alert",
    "hc_cinderella",
]


def matchup_features(
    team_a: pd.Series,
    team_b: pd.Series,
    seed_results: pd.DataFrame,
) -> np.ndarray:
    """
    Build a feature vector for (team_a vs team_b).
    team_a must be the higher seed (lower seed number).

    Returns a 1-D float32 array.
    """
    feats = []

    # Stat differences: positive means team_a has the edge
    for col in DIFF_FEATURES:
        a = _get(team_a, col)
        b = _get(team_b, col)
        feats.append(_diff(a, b))

    # Seed gap — how big is the upset potential?
    seed_a = int(team_a["SEED"])
    seed_b = int(team_b["SEED"])
    feats.append(float(seed_b - seed_a))

    # Historical seed win rates as calibration anchors
    feats.append(_seed_win_rate(seed_a, seed_results))
    feats.append(_seed_win_rate(seed_b, seed_results))
    feats.append(_seed_win_rate(seed_a, seed_results) - _seed_win_rate(seed_b, seed_results))

    # Heat Check flags for team_a (e.g., is the higher seed a Cinderella?)
    for col in FLAG_FEATURES:
        feats.append(float(_get(team_a, col) or 0))

    # Heat Check flags for team_b
    for col in FLAG_FEATURES:
        feats.append(float(_get(team_b, col) or 0))

    return np.array(feats, dtype=np.float32)


def feature_names() -> list:
    """Returns feature names in the same order as matchup_features()."""
    names = [f"{c}_diff" for c in DIFF_FEATURES]
    names += ["seed_gap", "seed_a_r64_rate", "seed_b_r64_rate", "seed_rate_diff"]
    names += [f"a_{c}" for c in FLAG_FEATURES]
    names += [f"b_{c}" for c in FLAG_FEATURES]
    return names


def _get(row: pd.Series, col: str):
    """Safely retrieve a value; return NaN if missing."""
    val = row.get(col, np.nan)
    if pd.isna(val):
        return np.nan
    return val


def _diff(a, b) -> float:
    """Return a - b, or NaN if either is missing."""
    if pd.isna(a) or pd.isna(b):
        return np.nan
    return float(a) - float(b)


def _seed_win_rate(seed: int, seed_results: pd.DataFrame) -> float:
    """Look up the historical R64 win rate for a given seed."""
    row = seed_results[seed_results["SEED"] == seed]
    if row.empty:
        return 0.5
    return float(row["r64_win_rate"].iloc[0])
