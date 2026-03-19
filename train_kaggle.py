"""
Train the March Madness model using Kaggle box score data only.

Steps:
  1. Compute per-team efficiency stats from regular season games (2003–2025)
  2. Build training pairs from historical NCAA tournament results + seeds
  3. Validate on held-out years (2023–2025) to get an honest Brier score
  4. Retrain on all data and save to models/kaggle_model.pkl

Usage:
    python train_kaggle.py
"""

import numpy as np
import pandas as pd
from pathlib import Path

from src.data import load_seed_results
from src.kaggle_features import (
    load_regular_season,
    compute_all_seasons,
    build_matchup_features,
)
from src.model import MarchMadnessModel

KAGGLE  = Path("data/kaggle")
MODELS  = Path("models")
MODELS.mkdir(exist_ok=True)

# Years withheld from training to evaluate real-world Brier score
VAL_SEASONS = {2023, 2024, 2025}


def parse_seed(seed_str: str) -> int:
    """Parse numeric seed from strings like 'W01', 'X11a', 'Z16b'."""
    return int("".join(c for c in seed_str[1:] if c.isdigit()))


def load_pom_ranks() -> dict:
    """
    Load KenPom (POM) ordinal ranks from Massey Ordinals at tournament time.
    Returns {(Season, TeamID): rank} using the latest available day each season.
    Uses day 133 (Selection Sunday) when available; earlier days otherwise.
    """
    mo  = pd.read_csv(KAGGLE / "MMasseyOrdinals.csv")
    pom = mo[mo["SystemName"] == "POM"].copy()

    # For each season, use the latest ranking day available
    latest = pom.groupby("Season")["RankingDayNum"].max().rename("LatestDay")
    pom    = pom.merge(latest, on="Season")
    pom    = pom[pom["RankingDayNum"] == pom["LatestDay"]]

    return {
        (int(row["Season"]), int(row["TeamID"])): int(row["OrdinalRank"])
        for _, row in pom.iterrows()
    }


def build_training_rows(
    season: int,
    season_stats: pd.DataFrame,
    tourney_results: pd.DataFrame,
    tourney_seeds: pd.DataFrame,
    seed_hist: pd.DataFrame,
    pom_ranks: dict,
) -> list:
    """
    Build (feature_vector, label) pairs from all tournament games in one season.

    label = 1 if the higher seed (better team) won
    label = 0 if the lower seed won (upset)
    """
    seeds = tourney_seeds[tourney_seeds["Season"] == season].copy()
    seeds["seed_num"] = seeds["Seed"].apply(parse_seed)
    seed_map = seeds.set_index("TeamID")["seed_num"].to_dict()

    rows = []
    for _, game in tourney_results[tourney_results["Season"] == season].iterrows():
        w_id = int(game["WTeamID"])
        l_id = int(game["LTeamID"])

        # Skip if either team has no regular-season stats or tournament seed
        if any(tid not in season_stats.index for tid in (w_id, l_id)):
            continue
        if any(tid not in seed_map for tid in (w_id, l_id)):
            continue

        w_seed = seed_map[w_id]
        l_seed = seed_map[l_id]

        # team_a = higher seed (lower seed number = better ranking)
        if w_seed <= l_seed:
            a_id, seed_a = w_id, w_seed
            b_id, seed_b = l_id, l_seed
            label = 1   # higher seed won
        else:
            a_id, seed_a = l_id, l_seed
            b_id, seed_b = w_id, w_seed
            label = 0   # upset — lower seed won

        pom_a = pom_ranks.get((season, a_id), np.nan)
        pom_b = pom_ranks.get((season, b_id), np.nan)

        feats = build_matchup_features(
            season_stats.loc[a_id], seed_a,
            season_stats.loc[b_id], seed_b,
            seed_hist,
            pom_rank_a=pom_a,
            pom_rank_b=pom_b,
        )
        rows.append((feats, label))

    return rows


def main():
    print("── Loading data ──────────────────────────────────────────")
    results        = load_regular_season()
    tourney_results= pd.read_csv(KAGGLE / "MNCAATourneyCompactResults.csv")
    tourney_seeds  = pd.read_csv(KAGGLE / "MNCAATourneySeeds.csv")
    seed_hist      = load_seed_results()
    pom_ranks      = load_pom_ranks()
    print(f"  POM ranks loaded: {len(pom_ranks)} team-season entries")

    print("── Computing season stats (all years) ────────────────────")
    all_stats = compute_all_seasons(results)

    print("── Building training data ────────────────────────────────")
    rows_by_season = {}
    tourney_seasons = set(tourney_results["Season"].unique())

    for season in sorted(all_stats):
        if season not in tourney_seasons:
            continue
        rows = build_training_rows(
            season, all_stats[season],
            tourney_results, tourney_seeds, seed_hist, pom_ranks,
        )
        rows_by_season[season] = rows
        print(f"  {season}: {len(rows)} games")

    # ── Validation on held-out years ──────────────────────────────
    train_rows = [r for s, rows in rows_by_season.items() for r in rows if s not in VAL_SEASONS]
    val_rows   = [r for s, rows in rows_by_season.items() for r in rows if s in VAL_SEASONS]

    X_train = np.array([r[0] for r in train_rows])
    y_train = np.array([r[1] for r in train_rows])
    X_val   = np.array([r[0] for r in val_rows])
    y_val   = np.array([r[1] for r in val_rows])

    print(f"\n  Train: {len(y_train)} games  |  Val (2023–2025): {len(y_val)} games")
    print(f"  Higher-seed win rate (train): {y_train.mean():.1%}")

    print("\n── Training on 2003–2022 for validation ─────────────────")
    val_model = MarchMadnessModel()
    val_model.fit(X_train, y_train)
    val_brier = val_model.brier_score(X_val, y_val)
    print(f"  Validation Brier score (2023–2025): {val_brier:.4f}")
    print(f"  (baseline: 0.25 = random | good: <0.20 | great: <0.17)")

    # ── Final model: retrain on all data ─────────────────────────
    print("\n── Retraining on all seasons ────────────────────────────")
    all_rows = [r for rows in rows_by_season.values() for r in rows]
    X_all = np.array([r[0] for r in all_rows])
    y_all = np.array([r[1] for r in all_rows])

    model = MarchMadnessModel()
    model.fit(X_all, y_all)

    out = MODELS / "kaggle_model.pkl"
    model.save(out)
    print(f"\n  Done. Validation Brier: {val_brier:.4f} → model saved to {out}")


if __name__ == "__main__":
    main()
