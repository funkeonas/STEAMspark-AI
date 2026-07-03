"""
STEAMSpark AI — a safety-conscious adaptive tutoring engine prototype.

This package is a small reference implementation of the architecture
described in the STEAMSpark AI technical work sample submitted to the
Singapore AI Safety Fellowship. It intentionally favors a narrow,
auditable design over a general-purpose model:

    * The engine only *sequences and adapts* pre-approved lesson content.
      It never generates new content for a child.
    * Every recommendation carries a confidence score. Low-confidence
      recommendations fall back to a safe default instead of guessing.
    * Every recommendation must pass through a FacilitatorGate (a human
      teacher/therapist approval step) before it is considered "live".
    * Evaluation is disaggregated by learner subgroup (e.g. language,
      response-time profile) rather than reported only in aggregate,
      so that the engine's performance on the smallest, most vulnerable
      subgroups cannot be hidden by a good overall average.
"""

from .engine import AdaptiveEngine, Recommendation
from .facilitator import FacilitatorGate
from .safety import SAFE_DEFAULT_DIFFICULTY, apply_safety_gate
from .bias_eval import disaggregated_accuracy
from .data import generate_synthetic_dataset

__all__ = [
    "AdaptiveEngine",
    "Recommendation",
    "FacilitatorGate",
    "SAFE_DEFAULT_DIFFICULTY",
    "apply_safety_gate",
    "disaggregated_accuracy",
    "generate_synthetic_dataset",
]

__version__ = "0.1.0"
