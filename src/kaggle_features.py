"""
Compute per-team season statistics from Kaggle box score data.

For each team-season we compute the Four Factors, efficiency metrics,
and a simple opponent-adjusted efficiency margin (SRS-style).

All stats use regular season games only — no tournament leakage.
"""

import numpy as np
import pandas as pd
from pathlib import Path

KAGGLE = Path(__file__).parent.parent / "data" / "kaggle"

# Stats used as (team_a - team_b) differences in the feature vector.
# Order here defines the feature vector order — don't change without retraining.
STAT_DIFFS = [
    "adj_em",       # Opponent-adjusted efficiency margin (best single predictor)
    "off_eff",      # Offensive efficiency (points per 100 possessions)
    "def_eff",      # Defensive efficiency (points allowed per 100 possessions)
    "efg",          # Effective FG% — shooting efficiency (offense)
    "efg_d",        # Effective FG% allowed — shooting efficiency (defense)
    "tov_pct",      # Turnover rate (lower = better for offense)
    "tov_pct_d",    # Forced turnover rate (higher = better for defense)
    "oreb_pct",     # Offensive rebound %
    "ftr",          # Free throw rate (FTA / FGA)
    "three_pct",    # 3-point % (variance indicator — upsets often 3PT-driven)
    "three_pct_d",  # 3-point % allowed
    "pace",         # Possessions per game (tempo mismatches matter)
    "win_pct",      # Season win %
]


def load_regular_season() -> pd.DataFrame:
    return pd.read_csv(KAGGLE / "MRegularSeasonDetailedResults.csv")


def compute_season_stats(season: int, results: pd.DataFrame) -> pd.DataFrame:
    """
    Compute per-team stats for one season from regular season box scores.
    Returns a DataFrame indexed by TeamID.
    """
    games      = results[results["Season"] == season]
    team_rows  = _reshape_to_team_rows(games)
    stats      = _aggregate_stats(team_rows)
    stats["adj_em"] = _adjusted_em(stats, team_rows)
    return stats


def compute_all_seasons(results: pd.DataFrame) -> dict:
    """
    Compute stats for every season in the data.
    Returns {season: stats_DataFrame} where each DataFrame is indexed by TeamID.
    """
    return {
        s: compute_season_stats(s, results)
        for s in sorted(results["Season"].unique())
    }


def build_matchup_features(
    stats_a: pd.Series,
    seed_a: int,
    stats_b: pd.Series,
    seed_b: int,
    seed_hist: pd.DataFrame,
    pom_rank_a: float = np.nan,
    pom_rank_b: float = np.nan,
) -> np.ndarray:
    """
    Build a feature vector for (team_a vs team_b).
    team_a must be the higher seed (lower seed number = better team).

    Features:
      - Stat differences (team_a - team_b) for each metric in STAT_DIFFS
      - Seed gap and historical seed win rates as calibration anchors
      - Raw seed numbers so the model learns seed-specific patterns
      - KenPom/POM rank advantage: pom_rank_b - pom_rank_a
        (positive when team_a is ranked better; NaN if unavailable)
    """
    feats = []

    for col in STAT_DIFFS:
        a = stats_a.get(col, np.nan)
        b = stats_b.get(col, np.nan)
        if pd.isna(a) or pd.isna(b):
            feats.append(np.nan)
        else:
            feats.append(float(a) - float(b))

    # Seed gap: positive = bigger potential upset
    feats.append(float(seed_b - seed_a))

    # Historical win rates by seed — hard prior on how seeds perform
    rate_a = _seed_win_rate(seed_a, seed_hist)
    rate_b = _seed_win_rate(seed_b, seed_hist)
    feats.append(rate_a)
    feats.append(rate_b)
    feats.append(rate_a - rate_b)

    # Raw seed numbers — captures non-linear seed effects (e.g. 5/12 upsets)
    feats.append(float(seed_a))
    feats.append(float(seed_b))

    # KenPom/POM rank advantage (positive = team_a ranked better; NaN = missing)
    if not (np.isnan(pom_rank_a) or np.isnan(pom_rank_b)):
        feats.append(float(pom_rank_b) - float(pom_rank_a))
    else:
        feats.append(np.nan)

    return np.array(feats, dtype=np.float32)


# ── internal helpers ──────────────────────────────────────────────────────────

def _reshape_to_team_rows(games: pd.DataFrame) -> pd.DataFrame:
    """
    Convert game-level rows (one per game) into team-level rows (two per game).
    Each row represents one team's perspective in one game.
    """
    loc_flip = {"H": "A", "A": "H", "N": "N"}

    winner = pd.DataFrame({
        "TeamID":  games["WTeamID"].values,
        "OppID":   games["LTeamID"].values,
        "Won":     1,
        "Pts":     games["WScore"].values,
        "OppPts":  games["LScore"].values,
        "FGM":     games["WFGM"].values,
        "FGA":     games["WFGA"].values,
        "FGM3":    games["WFGM3"].values,
        "FGA3":    games["WFGA3"].values,
        "FTA":     games["WFTA"].values,
        "OR":      games["WOR"].values,
        "DR":      games["WDR"].values,
        "TO":      games["WTO"].values,
        "OppFGM":  games["LFGM"].values,
        "OppFGA":  games["LFGA"].values,
        "OppFGM3": games["LFGM3"].values,
        "OppFGA3": games["LFGA3"].values,
        "OppFTA":  games["LFTA"].values,
        "OppOR":   games["LOR"].values,
        "OppDR":   games["LDR"].values,
        "OppTO":   games["LTO"].values,
    })

    loser = pd.DataFrame({
        "TeamID":  games["LTeamID"].values,
        "OppID":   games["WTeamID"].values,
        "Won":     0,
        "Pts":     games["LScore"].values,
        "OppPts":  games["WScore"].values,
        "FGM":     games["LFGM"].values,
        "FGA":     games["LFGA"].values,
        "FGM3":    games["LFGM3"].values,
        "FGA3":    games["LFGA3"].values,
        "FTA":     games["LFTA"].values,
        "OR":      games["LOR"].values,
        "DR":      games["LDR"].values,
        "TO":      games["LTO"].values,
        "OppFGM":  games["WFGM"].values,
        "OppFGA":  games["WFGA"].values,
        "OppFGM3": games["WFGM3"].values,
        "OppFGA3": games["WFGA3"].values,
        "OppFTA":  games["WFTA"].values,
        "OppOR":   games["WOR"].values,
        "OppDR":   games["WDR"].values,
        "OppTO":   games["WTO"].values,
    })

    return pd.concat([winner, loser], ignore_index=True)


def _poss(fga, or_, to, fta) -> np.ndarray:
    """Dean Oliver's possession estimate: FGA - OR + TO + 0.44*FTA."""
    return fga - or_ + to + 0.44 * fta


def _aggregate_stats(team_rows: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate per-game team rows into per-team season averages.
    Returns a DataFrame indexed by TeamID.
    """
    g = team_rows.copy()

    g["poss"]     = _poss(g["FGA"],    g["OR"],    g["TO"],    g["FTA"])
    g["opp_poss"] = _poss(g["OppFGA"], g["OppOR"], g["OppTO"], g["OppFTA"])

    # Efficiency
    g["off_eff"] = 100 * g["Pts"]    / g["poss"].clip(lower=1)
    g["def_eff"] = 100 * g["OppPts"] / g["opp_poss"].clip(lower=1)
    g["em"]      = g["off_eff"] - g["def_eff"]

    # Four Factors — offense
    g["efg"]     = (g["FGM"] + 0.5 * g["FGM3"]) / g["FGA"].clip(lower=1)
    g["tov_pct"] = g["TO"] / g["poss"].clip(lower=1)
    g["oreb_pct"]= g["OR"] / (g["OR"] + g["OppDR"]).clip(lower=1)
    g["ftr"]     = g["FTA"] / g["FGA"].clip(lower=1)
    g["three_pct"] = np.where(g["FGA3"] > 0, g["FGM3"] / g["FGA3"], np.nan)

    # Four Factors — defense
    g["efg_d"]      = (g["OppFGM"] + 0.5 * g["OppFGM3"]) / g["OppFGA"].clip(lower=1)
    g["tov_pct_d"]  = g["OppTO"] / g["opp_poss"].clip(lower=1)
    g["three_pct_d"]= np.where(g["OppFGA3"] > 0, g["OppFGM3"] / g["OppFGA3"], np.nan)

    # Pace and win %
    g["pace"] = g["poss"]

    agg = g.groupby("TeamID").agg(
        games    =("Won",        "count"),
        wins     =("Won",        "sum"),
        off_eff  =("off_eff",    "mean"),
        def_eff  =("def_eff",    "mean"),
        em       =("em",         "mean"),
        efg      =("efg",        "mean"),
        efg_d    =("efg_d",      "mean"),
        tov_pct  =("tov_pct",    "mean"),
        tov_pct_d=("tov_pct_d",  "mean"),
        oreb_pct =("oreb_pct",   "mean"),
        ftr      =("ftr",        "mean"),
        three_pct  =("three_pct",   "mean"),
        three_pct_d=("three_pct_d", "mean"),
        pace     =("pace",       "mean"),
    )
    agg["win_pct"] = agg["wins"] / agg["games"]
    return agg


def _adjusted_em(
    stats: pd.DataFrame,
    team_rows: pd.DataFrame,
    n_iter: int = 8,
) -> pd.Series:
    """
    SRS-style opponent-adjusted efficiency margin.

    Each iteration: adj_EM_i = raw_EM_i + avg(adj_EM of all opponents).
    Converges within ~5 iterations for typical college schedules.
    """
    adj      = stats["em"].copy()
    team_ids = team_rows["TeamID"].values
    opp_ids  = team_rows["OppID"].values

    for _ in range(n_iter):
        adj_dict   = adj.to_dict()
        opp_adj_em = np.array([adj_dict.get(oid, np.nan) for oid in opp_ids])
        sos        = (
            pd.Series(opp_adj_em, index=team_ids)
            .groupby(level=0)
            .mean()
        )
        adj = stats["em"] + sos.reindex(stats.index).fillna(0)

    return adj


def _seed_win_rate(seed: int, seed_hist: pd.DataFrame) -> float:
    row = seed_hist[seed_hist["SEED"] == seed]
    if row.empty:
        return 0.5
    return float(row["r64_win_rate"].iloc[0])
