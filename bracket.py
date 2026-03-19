"""
Simulate the March Madness bracket round-by-round and pick every game.

Usage:
    python bracket.py --teams data/raw/2026_bracket.csv

The bracket CSV must have these columns:
    TEAM     — team name (string)
    SEED     — seed 1–16 (int)
    REGION   — East | West | South | Midwest
    + all stat columns (same format as historical Barttorvik/EvanMiya/538 data)

For play-in games: resolve them manually first, then include only the 64
teams that start the main bracket.

Output:
    - Console: full bracket printed round by round with win probabilities
    - submissions/2026_bracket.csv: every predicted game with winner + probability
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import load_seed_results
from src.features import matchup_features
from src.model import MarchMadnessModel

MODELS_DIR = Path("models")
SUBMISSIONS_DIR = Path("submissions")
SUBMISSIONS_DIR.mkdir(exist_ok=True)

REGIONS = ["South", "Midwest", "East", "West"]

# Bracket order within a region — pairs of (higher_seed, lower_seed)
# Adjacent pairs feed into the same R32 game.
# Order: 1v16 and 8v9 → play each other in R32
#        5v12 and 4v13 → play each other in R32
#        6v11 and 3v14 → play each other in R32
#        7v10 and 2v15 → play each other in R32
REGION_SEED_PAIRS = [
    (1, 16), (8, 9),
    (5, 12), (4, 13),
    (6, 11), (3, 14),
    (7, 10), (2, 15),
]

# Final Four matchups: which two regions face off in each semifinal
# Standard NCAA bracket: South vs Midwest, East vs West
SEMIFINAL_PAIRS = [("South", "Midwest"), ("East", "West")]

ROUND_NAMES = {
    16: "Round of 64",
    8:  "Round of 32",
    4:  "Sweet Sixteen",
    2:  "Elite Eight",
}


# ── Core prediction ────────────────────────────────────────────────────────────

def predict_game(team_a: pd.Series, team_b: pd.Series, seed_results: pd.DataFrame,
                 model: MarchMadnessModel) -> tuple:
    """
    Predict one game.  team_a/b can be in any order — we sort internally.

    Returns:
        winner      (pd.Series)
        loser       (pd.Series)
        win_prob    float — P(higher seed / better seed wins)
        upset       bool  — True if the lower seed (worse team) wins
    """
    # Ensure team_a = higher seed (lower seed number)
    if team_a["SEED"] > team_b["SEED"]:
        team_a, team_b = team_b, team_a

    feats = matchup_features(team_a, team_b, seed_results)
    prob = float(model.predict_proba(feats.reshape(1, -1))[0])  # P(team_a wins)

    higher_seed_wins = prob >= 0.5
    winner = team_a if higher_seed_wins else team_b
    loser  = team_b if higher_seed_wins else team_a
    upset  = not higher_seed_wins

    return winner, loser, prob, upset


# ── Region simulation ──────────────────────────────────────────────────────────

def simulate_region(region_teams: pd.DataFrame, seed_results: pd.DataFrame,
                    model: MarchMadnessModel, region: str) -> tuple:
    """
    Simulate all four rounds within one region (R64 → R32 → S16 → E8).

    Returns:
        results   list of dicts — one per game
        champion  pd.Series     — the region winner
    """
    # Build ordered bracket slots: 16 teams in bracket position order
    def get_team(seed: int) -> pd.Series:
        row = region_teams[region_teams["SEED"] == seed]
        if row.empty:
            raise ValueError(f"No {seed}-seed found in {region} region.")
        if len(row) > 1:
            raise ValueError(
                f"Multiple {seed}-seeds in {region} region. "
                "Resolve play-in games first and include only 64 teams."
            )
        return row.iloc[0]

    # slots[i] and slots[i+1] are the two teams in one first-round game
    slots = []
    for seed_hi, seed_lo in REGION_SEED_PAIRS:
        slots.append(get_team(seed_hi))
        slots.append(get_team(seed_lo))

    results = []
    current = slots  # 16 teams at start

    while len(current) > 1:
        round_name = ROUND_NAMES[len(current)]
        next_round = []

        for i in range(0, len(current), 2):
            t_a, t_b = current[i], current[i + 1]
            winner, loser, prob, upset = predict_game(t_a, t_b, seed_results, model)

            # For display: label from higher-seed perspective
            higher = t_a if t_a["SEED"] <= t_b["SEED"] else t_b
            lower  = t_b if t_a["SEED"] <= t_b["SEED"] else t_a

            results.append({
                "region":              region,
                "round":               round_name,
                "higher_seed_team":    higher["TEAM"],
                "higher_seed_no":      int(higher["SEED"]),
                "lower_seed_team":     lower["TEAM"],
                "lower_seed_no":       int(lower["SEED"]),
                "higher_seed_win_prob": round(prob, 4),
                "predicted_winner":    winner["TEAM"],
                "upset":               upset,
            })

            next_round.append(winner)

        current = next_round

    return results, current[0]


# ── Final Four + Championship ──────────────────────────────────────────────────

def simulate_final_four(champions: dict, seed_results: pd.DataFrame,
                         model: MarchMadnessModel) -> tuple:
    """
    Simulate the Final Four and Championship.

    champions: {region_name: team_series}
    Returns results list and the overall champion.
    """
    results = []
    finalists = []

    for region_a, region_b in SEMIFINAL_PAIRS:
        t_a = champions[region_a]
        t_b = champions[region_b]
        winner, loser, prob, upset = predict_game(t_a, t_b, seed_results, model)

        higher = t_a if t_a["SEED"] <= t_b["SEED"] else t_b
        lower  = t_b if t_a["SEED"] <= t_b["SEED"] else t_a

        results.append({
            "region":              f"{region_a} vs {region_b}",
            "round":               "Final Four",
            "higher_seed_team":    higher["TEAM"],
            "higher_seed_no":      int(higher["SEED"]),
            "lower_seed_team":     lower["TEAM"],
            "lower_seed_no":       int(lower["SEED"]),
            "higher_seed_win_prob": round(prob, 4),
            "predicted_winner":    winner["TEAM"],
            "upset":               upset,
        })
        finalists.append(winner)

    # Championship
    t_a, t_b = finalists[0], finalists[1]
    winner, loser, prob, upset = predict_game(t_a, t_b, seed_results, model)

    higher = t_a if t_a["SEED"] <= t_b["SEED"] else t_b
    lower  = t_b if t_a["SEED"] <= t_b["SEED"] else t_a

    results.append({
        "region":              "Championship",
        "round":               "Championship",
        "higher_seed_team":    higher["TEAM"],
        "higher_seed_no":      int(higher["SEED"]),
        "lower_seed_team":     lower["TEAM"],
        "lower_seed_no":       int(lower["SEED"]),
        "higher_seed_win_prob": round(prob, 4),
        "predicted_winner":    winner["TEAM"],
        "upset":               upset,
    })

    return results, winner


# ── Display ────────────────────────────────────────────────────────────────────

def _fmt_team(name: str, seed: int, width: int = 22) -> str:
    label = f"({seed:2d}) {name}"
    return label.ljust(width)


def print_region(region: str, results: list, champion: pd.Series):
    print(f"\n{'═' * 56}")
    print(f"  {region.upper()} REGION")
    print(f"{'═' * 56}")

    rounds = ["Round of 64", "Round of 32", "Sweet Sixteen", "Elite Eight"]
    for rnd in rounds:
        games = [r for r in results if r["round"] == rnd]
        if not games:
            continue
        print(f"\n── {rnd} {'─' * (40 - len(rnd))}")
        for g in games:
            prob_pct = g["higher_seed_win_prob"] * 100
            winner_label = g["predicted_winner"]
            upset_tag = "  ⚡ UPSET" if g["upset"] else ""

            hi = _fmt_team(g["higher_seed_team"], g["higher_seed_no"])
            lo = _fmt_team(g["lower_seed_team"],  g["lower_seed_no"])

            # Show probability from winner's perspective
            display_prob = prob_pct if not g["upset"] else 100 - prob_pct
            print(f"  {hi} vs {lo}  →  {winner_label:<22} {display_prob:5.1f}%{upset_tag}")

    print(f"\n  ★  {region} Champion: {champion['TEAM']}  (seed {int(champion['SEED'])})")


def print_final_four(results: list, champion: pd.Series):
    print(f"\n{'═' * 56}")
    print(f"  FINAL FOUR  &  CHAMPIONSHIP")
    print(f"{'═' * 56}")

    for rnd in ["Final Four", "Championship"]:
        games = [r for r in results if r["round"] == rnd]
        if not games:
            continue
        label = "── Semifinals ─────────────────────────" if rnd == "Final Four" else "── Championship ───────────────────────"
        print(f"\n{label}")
        for g in games:
            prob_pct = g["higher_seed_win_prob"] * 100
            display_prob = prob_pct if not g["upset"] else 100 - prob_pct
            upset_tag = "  ⚡ UPSET" if g["upset"] else ""

            hi = _fmt_team(g["higher_seed_team"], g["higher_seed_no"])
            lo = _fmt_team(g["lower_seed_team"],  g["lower_seed_no"])
            print(f"  {hi} vs {lo}  →  {g['predicted_winner']:<22} {display_prob:5.1f}%{upset_tag}")

    print(f"\n  🏆  2026 Champion: {champion['TEAM']}  (seed {int(champion['SEED'])})")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Simulate the March Madness bracket.")
    parser.add_argument(
        "--teams",
        default="data/raw/2026_bracket.csv",
        help="Path to 64-team bracket CSV (TEAM, SEED, REGION + stat columns)",
    )
    parser.add_argument(
        "--out",
        default="submissions/2026_bracket.csv",
        help="Output CSV path for all predicted games",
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

    # Validate
    missing_cols = {"TEAM", "SEED", "REGION"} - set(teams.columns)
    if missing_cols:
        print(f"\nMissing required columns: {missing_cols}")
        sys.exit(1)

    if len(teams) != 64:
        print(f"  Warning: expected 64 teams, got {len(teams)}.")
        print("  If you have play-in teams (68), resolve play-in games first.")

    unknown_regions = set(teams["REGION"].unique()) - set(REGIONS)
    if unknown_regions:
        print(f"\nUnknown region(s): {unknown_regions}")
        print(f"REGION must be one of: {REGIONS}")
        sys.exit(1)

    # ── Simulate each region ───────────────────────────────────────────────────
    all_results = []
    champions = {}

    for region in REGIONS:
        region_teams = teams[teams["REGION"] == region].copy()
        try:
            results, champion = simulate_region(region_teams, seed_results, model, region)
        except ValueError as e:
            print(f"\nError in {region} region: {e}")
            sys.exit(1)

        print_region(region, results, champion)
        all_results.extend(results)
        champions[region] = champion

    # ── Final Four + Championship ──────────────────────────────────────────────
    ff_results, overall_champion = simulate_final_four(champions, seed_results, model)
    print_final_four(ff_results, overall_champion)
    all_results.extend(ff_results)

    # ── Save results ───────────────────────────────────────────────────────────
    df = pd.DataFrame(all_results)
    df.to_csv(args.out, index=False)
    print(f"\n── Results saved to {args.out}")

    upsets = df["upset"].sum()
    print(f"   Total games: {len(df)}  |  Upsets predicted: {upsets}")


def _print_template():
    print("\nNo bracket file found.")
    print("After Selection Sunday, create: data/raw/2026_bracket.csv")
    print("\nRequired columns:")
    print("  TEAM     — team name string")
    print("  SEED     — integer 1–16")
    print("  REGION   — East | West | South | Midwest")
    print("\nPlus all stat columns (same as the historical data format):")
    print("  bt_em, bt_o, bt_d, bt_hag, bt_efg, bt_efgd, bt_tov, bt_tovd,")
    print("  bt_oreb, bt_3pt, bt_3ptd, bt_exp, bt_talent, bt_hgt, bt_wab,")
    print("  bt_sos, bt_pppo, bt_pppd, bt_tempo, bt_ftr, bt_ftrd,")
    print("  em_o, em_d, em_rating, em_opp_adj, em_tempo,")
    print("  r538_power,")
    print("  ap_avg_rank, ap_weeks_ranked,")
    print("  hc_easy_draw, hc_tough_draw, hc_dark_horse, hc_upset_alert, hc_cinderella,")
    print("  hct_power, hct_path, hct_pool_value, hct_pool_srank, hct_power_path")
    print("\nEach region must have exactly one team per seed 1–16 (64 teams total).")
    print("If you have play-in games (First Four), resolve them first.")
    print("\nExample rows:")
    print("  TEAM,SEED,REGION,bt_em,bt_o,bt_d,...")
    print("  Duke,1,East,28.4,118.2,89.8,...")
    print("  Norfolk St,16,East,5.1,102.3,97.2,...")


if __name__ == "__main__":
    main()
