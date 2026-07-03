"""Adaptive difficulty-sequencing engine.

This is intentionally NOT a generative model. It predicts one thing --
the difficulty level a learner is likely ready for next -- from a small,
inspectable feature set, and always emits a confidence score alongside
the prediction so downstream safety logic (safety.py) can decide whether
to trust it.

Note that `support_need_flag` (whether a learner has a registered
support need) is deliberately excluded from the model's input features.
It is used only in bias_eval.py, for *disaggregated evaluation after the
fact* -- never as something the model conditions its predictions on.
This avoids the model learning to treat "has a support need" itself as
a predictive shortcut for difficulty, which would be both a fairness
and a safety problem.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .safety import apply_safety_gate, SAFE_DEFAULT_DIFFICULTY

FEATURE_COLUMNS = ["response_time_s", "hints_used", "prior_accuracy"]


@dataclass(frozen=True)
class Recommendation:
    learner_id: str
    difficulty: int
    confidence: float
    used_fallback: bool
    reason: str


class AdaptiveEngine:
    """Predicts whether a learner is ready to move up in difficulty.

    Internally this trains a simple logistic regression to predict
    `correct` (whether the learner answers correctly) from a handful of
    interaction features. The predicted probability is used both as the
    "should we increase difficulty" signal and, via distance from 0.5,
    as a confidence score for the safety gate.
    """

    def __init__(self, min_difficulty: int = 1, max_difficulty: int = 5):
        self.min_difficulty = min_difficulty
        self.max_difficulty = max_difficulty
        self._scaler = StandardScaler()
        self._model = LogisticRegression()
        self._fitted = False

    def fit(self, df: pd.DataFrame) -> "AdaptiveEngine":
        """Train on a DataFrame with FEATURE_COLUMNS and a `correct` column."""
        x = self._scaler.fit_transform(df[FEATURE_COLUMNS])
        y = df["correct"].values
        self._model.fit(x, y)
        self._fitted = True
        return self

    def _predict_proba_correct(self, row: pd.Series) -> float:
        x = self._scaler.transform(row[FEATURE_COLUMNS].to_frame().T)
        return float(self._model.predict_proba(x)[0, 1])

    def recommend(
        self,
        learner_id: str,
        row: pd.Series,
        current_difficulty: int,
        last_approved_difficulty: int | None = None,
    ) -> Recommendation:
        """Produce a (safety-gated) difficulty recommendation for one learner."""
        if not self._fitted:
            raise RuntimeError("Call .fit() before .recommend().")

        p_correct = self._predict_proba_correct(row)

        # Simple, auditable rule: confident success -> nudge up,
        # confident struggle -> nudge down, otherwise hold steady.
        if p_correct >= 0.7:
            predicted = min(current_difficulty + 1, self.max_difficulty)
        elif p_correct <= 0.35:
            predicted = max(current_difficulty - 1, self.min_difficulty)
        else:
            predicted = current_difficulty

        # Confidence = how far the model's probability is from a coin
        # flip, rescaled to [0, 1]. A prediction of exactly 0.5 carries
        # zero confidence; a prediction of 0.95 or 0.05 carries high
        # confidence.
        confidence = abs(p_correct - 0.5) * 2

        decision = apply_safety_gate(
            predicted_difficulty=predicted,
            confidence=confidence,
            last_approved_difficulty=last_approved_difficulty,
        )

        return Recommendation(
            learner_id=learner_id,
            difficulty=decision.difficulty,
            confidence=confidence,
            used_fallback=decision.used_fallback,
            reason=decision.reason,
        )

    def predict_correct_batch(self, df: pd.DataFrame) -> np.ndarray:
        """Vectorized prediction used by the bias-evaluation module."""
        if not self._fitted:
            raise RuntimeError("Call .fit() before predicting.")
        x = self._scaler.transform(df[FEATURE_COLUMNS])
        return self._model.predict(x)
