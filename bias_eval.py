"""Disaggregated evaluation utilities.

Design principle (work sample, section 4): "Evaluation is disaggregated
by disability category, language/accent, and device tier before any
model update is deployed, rather than relying on a single aggregate
accuracy figure that could mask poor performance for the smallest,
most vulnerable subgroups."

This module computes accuracy per subgroup and flags any subgroup whose
accuracy falls meaningfully below the overall average, rather than
reporting a single headline number.
"""

from __future__ import annotations

import pandas as pd


def disaggregated_accuracy(
    df: pd.DataFrame,
    predictions,
    label_col: str = "correct",
    group_cols: tuple[str, ...] = ("language", "support_need_flag"),
    flag_gap: float = 0.08,
) -> pd.DataFrame:
    """Compute prediction accuracy per subgroup, and flag underperforming ones.

    Args:
        df: DataFrame containing the true labels and the grouping columns.
        predictions: array-like of predicted labels, same length/order as df.
        label_col: name of the ground-truth column.
        group_cols: columns to disaggregate by (evaluated one at a time).
        flag_gap: a subgroup is flagged if its accuracy is more than
            `flag_gap` below the overall accuracy.

    Returns:
        A DataFrame with columns: group_col, group_value, n, accuracy,
        overall_accuracy, flagged.
    """
    working = df.copy()
    working["_pred"] = predictions
    working["_correct_pred"] = (working["_pred"] == working[label_col]).astype(int)

    overall_accuracy = working["_correct_pred"].mean()

    rows = []
    for group_col in group_cols:
        grouped = working.groupby(group_col)["_correct_pred"].agg(["mean", "count"])
        for group_value, stats in grouped.iterrows():
            accuracy = stats["mean"]
            rows.append({
                "group_col": group_col,
                "group_value": group_value,
                "n": int(stats["count"]),
                "accuracy": round(float(accuracy), 4),
                "overall_accuracy": round(float(overall_accuracy), 4),
                "flagged": bool(overall_accuracy - accuracy > flag_gap),
            })

    return pd.DataFrame(rows).sort_values(["group_col", "accuracy"]).reset_index(drop=True)
