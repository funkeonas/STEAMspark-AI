import pandas as pd

from steamspark.data import generate_synthetic_dataset
from steamspark.engine import AdaptiveEngine


def test_engine_fits_and_predicts():
    df = generate_synthetic_dataset(n_samples=300, seed=1)
    engine = AdaptiveEngine().fit(df)

    row = df.iloc[0]
    rec = engine.recommend(
        learner_id="learner-1",
        row=row,
        current_difficulty=3,
    )

    assert 1 <= rec.difficulty <= 5
    assert 0.0 <= rec.confidence <= 1.0
    assert rec.learner_id == "learner-1"


def test_recommend_before_fit_raises():
    engine = AdaptiveEngine()
    df = generate_synthetic_dataset(n_samples=10, seed=1)
    row = df.iloc[0]
    try:
        engine.recommend("learner-1", row, current_difficulty=3)
        assert False, "expected RuntimeError"
    except RuntimeError:
        pass


def test_difficulty_stays_within_bounds():
    df = generate_synthetic_dataset(n_samples=300, seed=2)
    engine = AdaptiveEngine(min_difficulty=1, max_difficulty=5).fit(df)

    row = df.iloc[0]
    rec_low = engine.recommend("learner-1", row, current_difficulty=1)
    rec_high = engine.recommend("learner-1", row, current_difficulty=5)

    assert 1 <= rec_low.difficulty <= 5
    assert 1 <= rec_high.difficulty <= 5


def test_support_need_flag_not_used_as_model_feature():
    from steamspark.engine import FEATURE_COLUMNS
    assert "support_need_flag" not in FEATURE_COLUMNS
