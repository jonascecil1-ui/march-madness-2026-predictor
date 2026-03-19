"""
Ensemble model for March Madness win probability prediction.

Architecture:
  - LightGBM: captures non-linear feature interactions
  - Logistic Regression: well-calibrated linear baseline (Bradley-Terry-style)
  - Equal-weight ensemble of both
  - Isotonic calibration on LightGBM to correct probability distortion

Optimized for Brier score — which rewards well-calibrated probabilities,
not just picking the right winner.
"""

import pickle
import numpy as np
from pathlib import Path

from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class MarchMadnessModel:

    def __init__(self):
        # HistGradientBoostingClassifier: same algorithm as LightGBM, built into sklearn,
        # no external dependencies. Handles NaN natively (no need to impute before training).
        self.lgbm = HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.03,
            max_depth=3,            # Shallow = less overfitting on small dataset
            min_samples_leaf=10,
            l2_regularization=2.0,
            random_state=42,
        )

        # Logistic Regression: median imputation → scale → L2 regularization
        # The Bradley-Terry-style linear model — well-calibrated, interpretable
        self.logreg = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.05, max_iter=2000, random_state=42)),
        ])

        self._calibrated_lgbm = None
        self._medians = None
        self.is_trained = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MarchMadnessModel":
        """Train both models. Calibrates the gradient booster with isotonic regression."""
        # Drop rows where every feature is NaN
        valid = ~np.isnan(X).all(axis=1)
        X, y = X[valid], y[valid]

        # HistGradientBoosting handles NaN natively — pass X as-is
        # Isotonic calibration corrects probability distortion → lower Brier score
        self._calibrated_lgbm = CalibratedClassifierCV(
            self.lgbm, method="isotonic", cv=5
        )
        self._calibrated_lgbm.fit(X, y)

        # LogReg pipeline includes its own imputer, so it also gets raw X
        self.logreg.fit(X, y)

        self.is_trained = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Returns P(higher seed wins) for each row in X.
        Clipped to [0.02, 0.98] — never predict certainty.
        """
        assert self.is_trained, "Call fit() first."

        # HistGradientBoosting handles NaN internally
        lgbm_p = self._calibrated_lgbm.predict_proba(X)[:, 1]
        # LogReg pipeline imputes internally
        logreg_p = self.logreg.predict_proba(X)[:, 1]

        ensemble = 0.5 * lgbm_p + 0.5 * logreg_p
        return np.clip(ensemble, 0.02, 0.98)

    def brier_score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Brier score = mean squared error of probabilities. Lower is better."""
        probs = self.predict_proba(X)
        return float(np.mean((probs - y) ** 2))

    def save(self, path: Path):
        with open(path, "wb") as f:
            pickle.dump(self, f)
        print(f"Model saved → {path}")

    @staticmethod
    def load(path: Path) -> "MarchMadnessModel":
        with open(path, "rb") as f:
            return pickle.load(f)
