"""
2026 NCAA Tournament bracket definition and simulation.

Defines the full 68-team bracket (including First Four) and simulates
every game using the trained model — returning a complete bracket tree
with win probabilities and predicted scores for each game.
"""

import numpy as np
import pandas as pd
from src.kaggle_features import build_matchup_features
from src.kenpom import load_kenpom_2026
from injury_adjust import (
    SEASON_OUT, FIRST_WEEKEND_OUT, QUESTIONABLE, RETURNING,
    REGIONS as INJURY_REGIONS, same_region,
)

# ── 2026 bracket structure ────────────────────────────────────────────────────
# (seed, team_name, kaggle_team_id)

REGIONS = {
    "East": [
        (1,  "Duke",          1181),
        (16, "Siena",         1373),
        (8,  "Ohio St",       1326),
        (9,  "TCU",           1395),
        (5,  "St John's",     1385),
        (12, "Northern Iowa", 1320),
        (4,  "Kansas",        1242),
        (13, "Cal Baptist",   1465),
        (6,  "Louisville",    1257),
        (11, "South Florida", 1378),
        (3,  "Michigan St",   1277),
        (14, "N Dakota St",   1295),
        (7,  "UCLA",          1417),
        (10, "UCF",           1416),
        (2,  "Connecticut",   1163),
        (15, "Furman",        1202),
    ],
    "South": [
        (1,  "Florida",       1196),
        (16, None,            None),   # First Four winner (Prairie View vs Lehigh)
        (8,  "Clemson",       1155),
        (9,  "Iowa",          1234),
        (5,  "Vanderbilt",    1435),
        (12, "McNeese St",    1270),
        (4,  "Nebraska",      1304),
        (13, "Troy",          1407),
        (6,  "N Carolina",    1314),
        (11, "VCU",           1433),
        (3,  "Illinois",      1228),
        (14, "Penn",          1335),
        (7,  "St Mary's CA",  1388),
        (10, "Texas A&M",     1401),
        (2,  "Houston",       1222),
        (15, "Idaho",         1225),
    ],
    "West": [
        (1,  "Arizona",       1112),
        (16, "LIU Brooklyn",  1254),
        (8,  "Villanova",     1437),
        (9,  "Utah St",       1429),
        (5,  "Wisconsin",     1458),
        (12, "High Point",    1219),
        (4,  "Arkansas",      1116),
        (13, "Hawaii",        1218),
        (6,  "BYU",           1140),
        (11, None,            None),   # First Four winner (Texas vs NC State)
        (3,  "Gonzaga",       1211),
        (14, "Kennesaw",      1244),
        (7,  "Miami FL",      1274),
        (10, "Missouri",      1281),
        (2,  "Purdue",        1345),
        (15, "Queens NC",     1474),
    ],
    "Midwest": [
        (1,  "Michigan",      1276),
        (16, None,            None),   # First Four winner (UMBC vs Howard)
        (8,  "Georgia",       1208),
        (9,  "St Louis",      1387),
        (5,  "Texas Tech",    1403),
        (12, "Akron",         1103),
        (4,  "Alabama",       1104),
        (13, "Hofstra",       1220),
        (6,  "Tennessee",     1397),
        (11, None,            None),   # First Four winner (Miami OH vs SMU)
        (3,  "Virginia",      1438),
        (14, "Wright St",     1460),
        (7,  "Kentucky",      1246),
        (10, "Santa Clara",   1365),
        (2,  "Iowa St",       1235),
        (15, "Tennessee St",  1398),
    ],
}

# First Four games — winners fill the None slots above
FIRST_FOUR = [
    {"region": "South", "seed": 16, "team_a": ("Prairie View", 1341), "team_b": ("Lehigh",   1250)},
    {"region": "West",  "seed": 11, "team_a": ("Texas",        1400), "team_b": ("NC State",  1301)},
    {"region": "Midwest","seed":16, "team_a": ("UMBC",         1420), "team_b": ("Howard",    1224)},
    {"region": "Midwest","seed":11, "team_a": ("Miami OH",     1275), "team_b": ("SMU",       1374)},
]

# Final Four pairings: which two region champions meet
SEMIFINAL_PAIRS = [("East", "South"), ("West", "Midwest")]

# League-average offensive efficiency — used for score prediction
LEAGUE_AVG_EFF = 105.0


# ── simulation ────────────────────────────────────────────────────────────────

def simulate_tournament(stats: pd.DataFrame, seed_hist: pd.DataFrame, model) -> dict:
    """
    Simulate the full 2026 NCAA Tournament.

    Returns a dict with:
      first_four, regions (each with rounds + champion), final_four, championship, champion
    """
    kenpom = load_kenpom_2026()

    # Step 1 — First Four
    first_four_results = []
    ff_winners = {}   # (region, seed) -> team_dict

    for ff in FIRST_FOUR:
        a = _team(ff["team_a"][0], ff["seed"], ff["team_a"][1])
        b = _team(ff["team_b"][0], ff["seed"], ff["team_b"][1])
        result = _simulate_game(a, b, stats, seed_hist, model, kenpom)
        result["region"] = ff["region"]
        first_four_results.append(result)
        ff_winners[(ff["region"], ff["seed"])] = result["winner"]

    # Step 2 — Fill First Four winners into each region, then simulate
    region_results   = {}
    region_champions = {}

    for region_name, seeds in REGIONS.items():
        teams = []
        for seed, name, tid in seeds:
            if name is None:
                teams.append(ff_winners[(region_name, seed)])
            else:
                teams.append(_team(name, seed, tid))

        rounds, champion = _simulate_region(teams, stats, seed_hist, model, kenpom)
        region_results[region_name]   = rounds
        region_champions[region_name] = champion

    # Step 3 — Final Four
    final_four = []
    finalists  = []

    for reg_a, reg_b in SEMIFINAL_PAIRS:
        champ_a = region_champions[reg_a]
        champ_b = region_champions[reg_b]
        result  = _simulate_game(champ_a, champ_b, stats, seed_hist, model, kenpom)
        result["region_a"] = reg_a
        result["region_b"] = reg_b
        final_four.append(result)
        finalists.append(result["winner"])

    # Step 4 — Championship
    championship = _simulate_game(finalists[0], finalists[1], stats, seed_hist, model, kenpom)

    return {
        "first_four":   first_four_results,
        "regions":      region_results,
        "final_four":   final_four,
        "championship": championship,
        "champion":     championship["winner"],
    }


# ── internal helpers ──────────────────────────────────────────────────────────

def _team(name: str, seed: int, team_id: int) -> dict:
    return {"name": name, "seed": seed, "id": team_id}


def _simulate_game(
    team_a: dict,
    team_b: dict,
    stats: pd.DataFrame,
    seed_hist: pd.DataFrame,
    model,
    kenpom: pd.DataFrame,
) -> dict:
    """
    Simulate one game. team_a/b can be in any order — function will sort
    so that the higher seed (lower number) is team_a for feature building.
    """
    # Ensure team_a = higher seed for feature construction
    if team_a["seed"] > team_b["seed"]:
        team_a, team_b = team_b, team_a

    a_id, b_id   = team_a["id"], team_b["id"]
    seed_a, seed_b = team_a["seed"], team_b["seed"]

    pom_a = kenpom.loc[a_id, "kp_rank"] if a_id in kenpom.index else np.nan
    pom_b = kenpom.loc[b_id, "kp_rank"] if b_id in kenpom.index else np.nan

    has_stats = (a_id in stats.index) and (b_id in stats.index)

    if has_stats:
        feats  = build_matchup_features(
            stats.loc[a_id], seed_a,
            stats.loc[b_id], seed_b,
            seed_hist,
            pom_rank_a=pom_a,
            pom_rank_b=pom_b,
        )
        prob_a = float(model.predict_proba(feats.reshape(1, -1))[0])
        score_a, score_b = _predict_score(stats.loc[a_id], stats.loc[b_id])
    else:
        # Fallback: seed-based probability only, no score prediction
        prob_a   = _seed_fallback_prob(seed_a, seed_b)
        score_a, score_b = 70, 65

    # Apply injury adjustments (same logic as injury_adjust.py)
    # prob_a = P(team_a wins) where team_a is the higher seed
    delta = 0.0
    in_same_region = same_region(a_id, b_id)
    for adj_map, region_gated in [
        (SEASON_OUT,        False),
        (FIRST_WEEKEND_OUT, True),
        (QUESTIONABLE,      False),
        (RETURNING,         False),
    ]:
        for team_id, d in adj_map.items():
            if region_gated and not in_same_region:
                continue
            if team_id == a_id:
                delta += d
            elif team_id == b_id:
                delta -= d
    prob_a = float(np.clip(prob_a + delta, 0.01, 0.99))

    higher_wins = prob_a >= 0.5
    winner      = team_a if higher_wins else team_b
    loser       = team_b if higher_wins else team_a

    # Score assignment: winner always has the higher score
    if higher_wins:
        win_score, lose_score = score_a, score_b
    else:
        win_score, lose_score = score_b, score_a

    return {
        "team_a":       team_a,
        "team_b":       team_b,
        "prob_a":       round(prob_a, 4),
        "prob_b":       round(1 - prob_a, 4),
        "score_a":      win_score  if higher_wins else lose_score,
        "score_b":      lose_score if higher_wins else win_score,
        "winner":       winner,
        "loser":        loser,
        "upset":        not higher_wins,
    }


def _simulate_region(teams: list, stats: pd.DataFrame, seed_hist: pd.DataFrame, model, kenpom: pd.DataFrame):
    """
    Simulate all four rounds of one region.
    teams: 16 team dicts in bracket order (1,16, 8,9, 5,12, 4,13, 6,11, 3,14, 7,10, 2,15).
    Returns (rounds_dict, champion_dict).
    """
    round_names = ["r64", "r32", "s16", "e8"]
    rounds      = {}
    current     = teams

    for round_name in round_names:
        games      = []
        next_round = []
        for i in range(0, len(current), 2):
            g = _simulate_game(current[i], current[i + 1], stats, seed_hist, model, kenpom)
            games.append(g)
            next_round.append(g["winner"])
        rounds[round_name] = games
        current            = next_round

    return rounds, current[0]


def _predict_score(stats_a: pd.Series, stats_b: pd.Series) -> tuple:
    """
    Estimate final score for a matchup.
    Uses each team's offensive efficiency vs the opponent's defense,
    scaled by the average pace of both teams.
    """
    poss    = (stats_a["pace"] + stats_b["pace"]) / 2
    pts_a   = stats_a["off_eff"] * (stats_b["def_eff"] / LEAGUE_AVG_EFF) * poss / 100
    pts_b   = stats_b["off_eff"] * (stats_a["def_eff"] / LEAGUE_AVG_EFF) * poss / 100
    return int(round(pts_a)), int(round(pts_b))


def _seed_fallback_prob(seed_a: int, seed_b: int) -> float:
    """Simple seed-based probability when stats are unavailable."""
    seed_win_rates = {
        1: 0.985, 2: 0.940, 3: 0.845, 4: 0.790, 5: 0.645,
        6: 0.630, 7: 0.605, 8: 0.490, 9: 0.510, 10: 0.395,
        11: 0.370, 12: 0.355, 13: 0.210, 14: 0.155, 15: 0.060, 16: 0.015,
    }
    rate_a = seed_win_rates.get(seed_a, 0.5)
    rate_b = seed_win_rates.get(seed_b, 0.5)
    total  = rate_a + rate_b
    return rate_a / total if total > 0 else 0.5
