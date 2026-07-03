from steamspark.safety import apply_safety_gate, SAFE_DEFAULT_DIFFICULTY


def test_high_confidence_uses_prediction():
    decision = apply_safety_gate(predicted_difficulty=4, confidence=0.9)
    assert decision.difficulty == 4
    assert decision.used_fallback is False


def test_low_confidence_falls_back_to_global_default():
    decision = apply_safety_gate(predicted_difficulty=5, confidence=0.1)
    assert decision.difficulty == SAFE_DEFAULT_DIFFICULTY
    assert decision.used_fallback is True


def test_low_confidence_falls_back_to_last_approved_when_available():
    decision = apply_safety_gate(
        predicted_difficulty=5, confidence=0.1, last_approved_difficulty=3
    )
    assert decision.difficulty == 3
    assert decision.used_fallback is True


def test_confidence_exactly_at_threshold_is_trusted():
    decision = apply_safety_gate(predicted_difficulty=3, confidence=0.65, threshold=0.65)
    assert decision.used_fallback is False
