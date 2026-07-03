import pytest

from steamspark.engine import Recommendation
from steamspark.facilitator import FacilitatorGate


def make_recommendation(difficulty=3):
    return Recommendation(
        learner_id="learner-1",
        difficulty=difficulty,
        confidence=0.8,
        used_fallback=False,
        reason="test",
    )


def test_recommendation_is_not_live_until_approved():
    gate = FacilitatorGate(learner_id="learner-1")
    gate.submit_for_review(make_recommendation(4))

    assert gate.has_pending_review is True
    assert gate.last_approved_difficulty is None  # not yet live


def test_approve_makes_recommendation_live():
    gate = FacilitatorGate(learner_id="learner-1")
    gate.submit_for_review(make_recommendation(4))

    approved = gate.approve()

    assert approved == 4
    assert gate.last_approved_difficulty == 4
    assert gate.has_pending_review is False


def test_facilitator_can_override_ai_recommendation():
    gate = FacilitatorGate(learner_id="learner-1")
    gate.submit_for_review(make_recommendation(5))

    overridden = gate.reject(override_difficulty=2)

    assert overridden == 2
    assert gate.last_approved_difficulty == 2


def test_approve_without_pending_raises():
    gate = FacilitatorGate(learner_id="learner-1")
    with pytest.raises(ValueError):
        gate.approve()
