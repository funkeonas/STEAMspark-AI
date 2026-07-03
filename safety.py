"""Fail-safe defaults for the adaptive engine.

Design principle (from the STEAMSpark AI work sample, section 6):
"If the adaptive engine's confidence in a recommendation falls below a
defined threshold ... the system defaults to the last facilitator-approved
lesson plan rather than improvising."

This module implements that rule in isolation from the prediction model,
so the safety behavior can be tested and audited independently of
whatever model is used for difficulty prediction.
"""

from __future__ import annotations

from dataclasses import dataclass

# Difficulty levels are represented as integers 1 (easiest) .. 5 (hardest).
SAFE_DEFAULT_DIFFICULTY = 2  # a deliberately conservative, easy-leaning default

DEFAULT_CONFIDENCE_THRESHOLD = 0.65


@dataclass(frozen=True)
class SafetyDecision:
    difficulty: int
    used_fallback: bool
    reason: str


def apply_safety_gate(
    predicted_difficulty: int,
    confidence: float,
    last_approved_difficulty: int | None = None,
    threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> SafetyDecision:
    """Decide the difficulty level to actually present to the learner.

    If confidence is below `threshold`, ignore the model's prediction
    and fall back to the last facilitator-approved difficulty (or the
    global safe default if none exists yet). This guarantees the system
    never acts on a low-confidence prediction, regardless of what the
    underlying model outputs.
    """
    if confidence < threshold:
        fallback = (
            last_approved_difficulty
            if last_approved_difficulty is not None
            else SAFE_DEFAULT_DIFFICULTY
        )
        return SafetyDecision(
            difficulty=fallback,
            used_fallback=True,
            reason=(
                f"confidence {confidence:.2f} below threshold {threshold:.2f}; "
                f"used {'last approved plan' if last_approved_difficulty is not None else 'global safe default'}"
            ),
        )

    return SafetyDecision(
        difficulty=predicted_difficulty,
        used_fallback=False,
        reason=f"confidence {confidence:.2f} met threshold {threshold:.2f}",
    )
