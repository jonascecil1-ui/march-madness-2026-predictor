"""
Generate 2026 tournament predictions using the Kaggle-trained model.

Reads the competition matchup file, computes 2026 team stats from the
regular season, and fills in the Predictions column (P(HigherSeed wins)).

Usage:
    python predict_2026.py
"""

import numpy as np
import pandas as pd
from pathlib import Path

from src.data import load_seed_results
from src.kaggle_features import load_regular_season, compute_season_stats, build_matchup_features
from src.kenpom import load_kenpom_2026
from src.model import MarchMadnessModel

MATCHUPS_FILE = Path("/Users/jonascecil/Downloads/2026_Potential_Matchups.csv")
MODEL_FILE    = Path("models/kaggle_model.pkl")
OUT_FILE      = Path("submissions/2026_predictions.csv")

Path("submissions").mkdir(exist_ok=True)


def main():
    print("── Loading model and data ────────────────────────────────")
    model     = MarchMadnessModel.load(MODEL_FILE)
    results   = load_regular_season()
    seed_hist = load_seed_results()
    matchups  = pd.read_csv(MATCHUPS_FILE)

    print("── Computing 2026 team stats ─────────────────────────────")
    stats  = compute_season_stats(2026, results)
    kenpom = load_kenpom_2026()
    print(f"  {len(stats)} teams with 2026 regular season data")
    print(f"  {len(kenpom)} teams with 2026 KenPom ratings")

    print("\n── Generating predictions ────────────────────────────────")
    predictions = []
    missing     = []

    for _, row in matchups.iterrows():
        a_id   = int(row["HigherSeedID"])
        b_id   = int(row["LowerSeedID"])
        seed_a = int(row["HigherSeedNum"])
        seed_b = int(row["LowerSeedNum"])

        if a_id not in stats.index or b_id not in stats.index:
            predictions.append(np.nan)
            missing.append((row["HigherSeed"], row["LowerSeed"]))
            continue

        pom_a = kenpom.loc[a_id, "kp_rank"] if a_id in kenpom.index else np.nan
        pom_b = kenpom.loc[b_id, "kp_rank"] if b_id in kenpom.index else np.nan

        feats = build_matchup_features(
            stats.loc[a_id], seed_a,
            stats.loc[b_id], seed_b,
            seed_hist,
            pom_rank_a=pom_a,
            pom_rank_b=pom_b,
        )
        prob = float(model.predict_proba(feats.reshape(1, -1))[0])
        predictions.append(round(prob, 4))

    matchups["Predictions"] = predictions
    matchups.to_csv(OUT_FILE, index=False)

    filled = matchups["Predictions"].notna().sum()
    print(f"  {filled} / {len(matchups)} matchups predicted")

    if missing:
        print(f"  {len(missing)} matchups skipped (teams not in 2026 data):")
        for a, b in missing[:10]:
            print(f"    {a} vs {b}")

    probs = matchups["Predictions"].dropna()
    print(f"\n  Probability distribution:")
    print(f"    Mean:   {probs.mean():.3f}")
    print(f"    Median: {probs.median():.3f}")
    print(f"    Upsets predicted (< 0.5): {(probs < 0.5).sum()}")
    print(f"\n  Saved → {OUT_FILE}")


if __name__ == "__main__":
    main()
