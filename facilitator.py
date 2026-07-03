"""Human-in-the-loop approval layer.

Design principle (work sample, section 2 & 3): "Every AI-generated
recommendation passes through a facilitator (teacher or therapist)
dashboard before it changes what a child sees." This module models
that gate as an explicit, inspectable state machine rather than an
implicit assumption -- so a missing approval step is a visible bug,
not a silent one.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class FacilitatorGate:
    """Tracks pending and approved recommendations for one learner."""

    learner_id: str
    last_approved_difficulty: int | None = None
    _pending: dict | None = field(default=None, repr=False)

    def submit_for_review(self, recommendation) -> None:
        """Queue a recommendation for facilitator review. Does NOT apply it."""
        self._pending = {
            "difficulty": recommendation.difficulty,
            "reason": recommendation.reason,
            "used_fallback": recommendation.used_fallback,
        }

    def approve(self) -> int:
        """Facilitator approves the pending recommendation; it becomes live."""
        if self._pending is None:
            raise ValueError("No pending recommendation to approve.")
        self.last_approved_difficulty = self._pending["difficulty"]
        self._pending = None
        return self.last_approved_difficulty

    def reject(self, override_difficulty: int) -> int:
        """Facilitator rejects the AI's suggestion and sets their own value."""
        self.last_approved_difficulty = override_difficulty
        self._pending = None
        return self.last_approved_difficulty

    @property
    def has_pending_review(self) -> bool:
        return self._pending is not None
