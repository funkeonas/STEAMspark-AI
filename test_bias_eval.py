from steamspark.bias_eval import disaggregated_accuracy
from steamspark.data import generate_synthetic_dataset
from steamspark.engine import AdaptiveEngine


def test_disaggregated_accuracy_returns_expected_columns():
    df = generate_synthetic_dataset(n_samples=400, seed=3)
    engine = AdaptiveEngine().fit(df)
    preds = engine.predict_correct_batch(df)

    report = disaggregated_accuracy(df, preds)

    expected_cols = {"group_col", "group_value", "n", "accuracy", "overall_accuracy", "flagged"}
    assert expected_cols.issubset(set(report.columns))
    assert set(report["group_col"].unique()) == {"language", "support_need_flag"}


def test_disaggregated_accuracy_flags_underperforming_subgroup():
    df = generate_synthetic_dataset(n_samples=800, seed=4)
    engine = AdaptiveEngine().fit(df)
    preds = engine.predict_correct_batch(df)

    report = disaggregated_accuracy(df, preds, flag_gap=0.0)

    # With flag_gap=0, any subgroup below overall accuracy is flagged --
    # this just confirms the flagging mechanism actually fires on real
    # (synthetic) data rather than always returning False.
    assert report["flagged"].any() or report["accuracy"].nunique() == 1
