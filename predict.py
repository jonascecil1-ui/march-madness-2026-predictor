"""
Generate the competition submission CSV for the 2026 tournament.

Usage:
    python predict.py --teams data/raw/2026_teams.csv

The 2026 teams CSV should have the same columns as the historical data
(pulled from Barttorvik, EvanMiya, 538, etc. after Selection Sunday).
A template showing the required format will be printed if the file is missing.

Output:
    submissions/2026_predictions.csv  — all 2,278 possible matchups with win probabilities
"""

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import load_seed_results
from src.features import matchup_features
from src.model import MarchMadnessModel

MODELS_DIR    = Path("models")
SUBMISSIONS_DIR = Path("submissions")
SUBMISSIONS_DIR.mkdir(exist_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--teams",
        default="data/raw/2026_teams.csv",
        help="Path to 2026 team stats CSV",
    )
    parser.add_argument(
        "--out",
        default="submissions/2026_predictions.csv",
        help="Where to write the submission CSV",
    )
    args = parser.parse_args()

    teams_path = Path(args.teams)
    if not teams_path.exists():
        _print_template()
        sys.exit(1)

    model_path = MODELS_DIR / "model.pkl"
    if not model_path.exists():
        print("No trained model found. Run: python train.py")
        sys.exit(1)

    print("── Loading model and data ────────────────────────────")
    model = MarchMadnessModel.load(model_path)
    seed_results = load_seed_results()
    teams = pd.read_csv(teams_path)
    print(f"  {len(teams)} teams loaded")

    if len(teams) != 68:
        print(f"  Warning: expected 68 teams, got {len(teams)}")

    print("\n── Generating predictions ────────────────────────────")
    rows = []
    team_list = [teams.iloc[i] for i in range(len(teams))]

    for team_a, team_b in itertools.combinations(team_list, 2):
        # team_a is always the higher seed (lower seed number = better)
        if team_a["SEED"] > team_b["SEED"]:
            team_a, team_b = team_b, team_a

        feats = matchup_features(team_a, team_b, seed_results)
        prob = float(model.predict_proba(feats.reshape(1, -1))[0])

        rows.append({
            "higher_seed_team":    team_a["TEAM"],
            "lower_seed_team":     team_b["TEAM"],
            "higher_seed_win_prob": round(prob, 4),
        })

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)

    print(f"  {len(df)} matchups written to {args.out}")
    print(f"\n  Prob distribution:")
    print(f"    Mean:   {df['higher_seed_win_prob'].mean():.3f}")
    print(f"    Median: {df['higher_seed_win_prob'].median():.3f}")
    print(f"    < 0.5 (upsets predicted): {(df['higher_seed_win_prob'] < 0.5).sum()}")


def _print_template():
    print("\nNo 2026 teams file found.")
    print("After Selection Sunday, create: data/raw/2026_teams.csv")
    print("\nRequired columns (match historical data format):")
    print("  YEAR, TEAM NO, TEAM, SEED")
    print("  bt_em, bt_o, bt_d, bt_hag, bt_efg, bt_efgd, ...")
    print("  em_o, em_d, em_rating, em_opp_adj, em_tempo, em_killshots")
    print("  r538_power")
    print("  ap_avg_rank, ap_weeks_ranked, ap_best_rank")
    print("  hc_easy_draw, hc_tough_draw, hc_dark_horse, hc_upset_alert, hc_cinderella")
    print("  hct_power, hct_path, hct_pool_value, hct_pool_srank, hct_power_path")
    print("\nSee src/data.py for exact column names from each source.")


if __name__ == "__main__":
    main()
