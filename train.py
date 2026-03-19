"""
Train the March Madness model on all available historical data.

Usage:
    python train.py

Outputs:
    models/model.pkl  — trained model ready for prediction
"""

import numpy as np
import pandas as pd
from pathlib import Path

from src.data import load_teams, load_seed_results
from src.matchups import build_training_data, FIRST_ROUND_PAIRS, _get_first_round_pairs
from src.model import MarchMadnessModel

MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)


def main():
    print("── Loading data ──────────────────────────────────────")
    teams = load_teams()
    seed_results = load_seed_results()

    years = sorted(teams["YEAR"].unique())
    print(f"  {len(teams)} team-seasons | {len(years)} tournament years")
    print(f"  Years: {years}")

    print("\n── Building training matchups ────────────────────────")
    X, y = build_training_data(teams, seed_results)
    n_upsets = int((y == 0).sum())
    n_favored = int((y == 1).sum())
    print(f"  {len(y)} matchups total")
    print(f"  {n_favored} higher-seed wins | {n_upsets} upsets ({100*n_upsets/len(y):.1f}%)")

    print("\n── Leave-one-year-out cross-validation ───────────────")
    cv_brier = _leave_one_year_out_cv(teams, seed_results)
    print(f"  CV Brier score: {cv_brier:.4f}  ← real estimate of out-of-sample performance")

    print("\n── Training final model on all data ──────────────────")
    model = MarchMadnessModel()
    model.fit(X, y)
    train_brier = model.brier_score(X, y)
    print(f"  Training Brier score: {train_brier:.4f}")

    model.save(MODELS_DIR / "model.pkl")
    print("\nDone. Run predict.py after adding 2026 team data.")


def _leave_one_year_out_cv(teams: pd.DataFrame, seed_results) -> float:
    """
    Hold out one tournament year at a time. Train on the rest, evaluate on holdout.
    This respects the temporal structure of the data better than random K-fold.
    """
    import pandas as pd

    years = sorted(teams["YEAR"].unique())
    brier_scores = []

    for holdout_year in years:
        train_teams = teams[teams["YEAR"] != holdout_year]
        test_teams  = teams[teams["YEAR"] == holdout_year]

        X_train, y_train = build_training_data(train_teams, seed_results)
        test_pairs = _get_first_round_pairs(test_teams, seed_results)

        if not test_pairs or len(X_train) == 0:
            continue

        X_test = np.array([p[0] for p in test_pairs], dtype=np.float32)
        y_test = np.array([p[1] for p in test_pairs], dtype=np.float32)

        model = MarchMadnessModel()
        model.fit(X_train, y_train)
        score = model.brier_score(X_test, y_test)
        brier_scores.append(score)
        print(f"  {holdout_year}: Brier = {score:.4f}  ({len(y_test)} games)")

    return float(np.mean(brier_scores))


if __name__ == "__main__":
    main()
