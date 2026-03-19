"""
Reconstruct historical first-round matchups for training.

NCAA first-round seed pairings are fixed: 1v16, 8v9, 5v12, 4v13, 6v11,
3v14, 7v10, 2v15. Each pair plays once per region (4 regions), so there
are 32 first-round games per year.

We don't have region data, so we can't know which specific 1-seed played
which specific 16-seed. Instead, we pair winners with losers from the same
seed groups. This introduces minor noise but averages out over many years.
"""

import numpy as np
import pandas as pd
from .features import matchup_features

# Standard first-round pairings (lower seed number = better ranking)
FIRST_ROUND_PAIRS = [
    (1, 16), (8, 9), (5, 12), (4, 13),
    (6, 11), (3, 14), (7, 10), (2, 15),
]

# Second-round seed groups: winners of each pair meet each other
# e.g., winner of 1v16 plays winner of 8v9
SECOND_ROUND_GROUPS = [
    {1, 16, 8, 9},
    {5, 12, 4, 13},
    {6, 11, 3, 14},
    {2, 15, 7, 10},
]


def build_training_data(
    teams: pd.DataFrame,
    seed_results: pd.DataFrame,
) -> tuple:
    """
    Reconstruct first and second round matchups across all years.
    Using both rounds roughly doubles training data vs first round alone.

    y=1: higher seed (better team) won.
    y=0: lower seed (worse team) won — an upset.
    """
    X, y = [], []

    for year in sorted(teams["YEAR"].unique()):
        year_teams = teams[teams["YEAR"] == year]

        for feats, outcome in _get_first_round_pairs(year_teams, seed_results):
            X.append(feats)
            y.append(outcome)

        for feats, outcome in _get_second_round_pairs(year_teams, seed_results):
            X.append(feats)
            y.append(outcome)

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def _get_first_round_pairs(
    year_teams: pd.DataFrame,
    seed_results: pd.DataFrame,
) -> list:
    """
    For one tournament year, reconstruct all first-round matchups.
    Returns list of (feature_vector, outcome) tuples.
    """
    pairs = []

    for seed_hi, seed_lo in FIRST_ROUND_PAIRS:
        hi_teams = year_teams[year_teams["SEED"] == seed_hi]
        lo_teams = year_teams[year_teams["SEED"] == seed_lo]

        if hi_teams.empty or lo_teams.empty:
            continue

        # Won first round = made it to Round of 32 or further (ROUND <= 32)
        # Lost first round = eliminated in Round of 64 (ROUND == 64)
        # ROUND == 68 = lost in play-in game, skip entirely
        hi_won  = hi_teams[hi_teams["ROUND"] <= 32]
        hi_lost = hi_teams[hi_teams["ROUND"] == 64]
        lo_won  = lo_teams[lo_teams["ROUND"] <= 32]
        lo_lost = lo_teams[lo_teams["ROUND"] == 64]

        # Cases where the higher seed (seed_hi) won
        for i in range(min(len(hi_won), len(lo_lost))):
            team_a = hi_won.iloc[i]   # higher seed (better)
            team_b = lo_lost.iloc[i]  # lower seed (worse)
            feats = matchup_features(team_a, team_b, seed_results)
            pairs.append((feats, 1))

        # Cases where the lower seed won (upsets)
        for i in range(min(len(lo_won), len(hi_lost))):
            team_a = hi_lost.iloc[i]  # higher seed (better, but lost)
            team_b = lo_won.iloc[i]   # lower seed (worse, but won)
            feats = matchup_features(team_a, team_b, seed_results)
            pairs.append((feats, 0))

    return pairs


def _get_second_round_pairs(
    year_teams: pd.DataFrame,
    seed_results: pd.DataFrame,
) -> list:
    """
    Reconstruct Round of 32 matchups from tournament results.

    Each second-round game is between the winner of one first-round pairing
    and the winner of another (within the same region). We group seeds by
    which quarter of the bracket they came from and pair winners vs losers.

    Won R32  = ROUND <= 16 (reached Sweet Sixteen or further)
    Lost R32 = ROUND == 32 (won R64 but lost in R32)
    """
    pairs = []

    for seed_group in SECOND_ROUND_GROUPS:
        group_teams = year_teams[year_teams["SEED"].isin(seed_group)]

        # Only include teams that made it past the first round
        r32_participants = group_teams[group_teams["ROUND"] <= 32]

        won_r32  = r32_participants[r32_participants["ROUND"] <= 16]
        lost_r32 = r32_participants[r32_participants["ROUND"] == 32]

        if won_r32.empty or lost_r32.empty:
            continue

        for i in range(min(len(won_r32), len(lost_r32))):
            winner = won_r32.iloc[i]
            loser  = lost_r32.iloc[i]

            # team_a = higher seed (lower number), team_b = lower seed
            if winner["SEED"] <= loser["SEED"]:
                team_a, team_b, outcome = winner, loser, 1
            else:
                team_a, team_b, outcome = loser, winner, 0

            feats = matchup_features(team_a, team_b, seed_results)
            pairs.append((feats, outcome))

    return pairs
