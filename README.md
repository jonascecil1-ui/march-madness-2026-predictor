# 2026 March Madness Predictor

**Authors:** Jonas Cecil, Akshay Chugh
**Email:** jcecil@wisc.edu

## Data Sources
- Kaggle March Madness dataset (MRegularSeasonDetailedResults, MNCAATourneyCompactResults, MNCAATourneySeeds, MTeamSpellings, MMasseyOrdinals)
- KenPom 2026 ratings (manually collected from kenpom.com subscription)
- Injury reports: The Athletic (March 17–18, 2026), NBC Sports (March 17, 2026)

## How it works
1. `train_kaggle.py` — trains a gradient boosting + logistic regression ensemble on historical tournament data (2003–2025). Validation Brier score: 0.1702
2. `predict_2026.py` — generates win probabilities for all 2278 possible 2026 matchups
3. `injury_adjust.py` — applies manual injury adjustments based on pre-tournament reports

## Submission
`2026_predictions_injury_adjusted.csv` — final submission file
