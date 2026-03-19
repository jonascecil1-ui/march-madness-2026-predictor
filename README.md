# 2026 March Madness Predictor

Predicts NCAA Tournament outcomes using Kaggle box score data, KenPom 2026 ratings, and injury-adjusted probabilities.

## Deliverables

- `submissions/2026_predictions_injury_adjusted.csv` — final submission (2278 matchups, injury-adjusted)
- `submissions/2026_predictions.csv` — base model predictions (no injury adjustments)

## How it works

1. **Features**: Four Factors (eFG%, TOV%, OREB%, FTR), opponent-adjusted efficiency margin (SRS-style), offensive/defensive efficiency, pace, win%, KenPom 2026 AdjEM rank
2. **Model**: HistGradientBoostingClassifier + LogisticRegression ensemble with isotonic calibration
3. **Validation Brier score**: 0.1702 (holdout 2023–2025)
4. **Injury adjustments**: manually applied based on The Athletic + NBC Sports reports (March 17–19, 2026)

## Setup

```bash
pip install flask scikit-learn pandas numpy
```

Download Kaggle data files into `data/kaggle/`:
- MRegularSeasonDetailedResults.csv
- MNCAATourneyCompactResults.csv
- MNCAATourneySeeds.csv
- MTeamSpellings.csv
- MMasseyOrdinals.csv

## Usage

```bash
# Train model
python train_kaggle.py

# Generate predictions
python predict_2026.py

# Apply injury adjustments
python injury_adjust.py

# Visualize bracket
python app.py   # open http://localhost:8080
```
