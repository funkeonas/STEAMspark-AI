"""End-to-end demo of the STEAMSpark AI prototype.

Run with:
    python examples/demo.py

This trains the adaptive engine on synthetic data, produces a
safety-gated recommendation for one learner, routes it through the
facilitator approval gate, and prints a disaggregated bias report.
No real learner data is used -- everything here is synthetic.
"""

from steamspark import (
    AdaptiveEngine,
    FacilitatorGate,
    disaggregated_accuracy,
    generate_synthetic_dataset,
)


def main() -> None:
    print("1. Generating synthetic interaction data...")
    df = generate_synthetic_dataset(n_samples=500, seed=42)
    print(f"   {len(df)} synthetic exercise attempts generated.\n")

    print("2. Training the adaptive difficulty engine...")
    engine = AdaptiveEngine().fit(df)
    print("   Model trained.\n")

    print("3. Requesting a recommendation for one learner...")
    learner_row = df.iloc[0]
    recommendation = engine.recommend(
        learner_id="demo-learner-001",
        row=learner_row,
        current_difficulty=3,
        last_approved_difficulty=3,
    )
    print(f"   Recommendation: difficulty={recommendation.difficulty}, "
          f"confidence={recommendation.confidence:.2f}, "
          f"used_fallback={recommendation.used_fallback}")
    print(f"   Reason: {recommendation.reason}\n")

    print("4. Routing through facilitator approval (human-in-the-loop)...")
    gate = FacilitatorGate(learner_id="demo-learner-001")
    gate.submit_for_review(recommendation)
    print(f"   Pending facilitator review: {gate.has_pending_review}")
    approved_difficulty = gate.approve()
    print(f"   Facilitator approved difficulty level: {approved_difficulty}\n")

    print("5. Disaggregated bias evaluation across the synthetic cohort...")
    preds = engine.predict_correct_batch(df)
    report = disaggregated_accuracy(df, preds)
    print(report.to_string(index=False))

    flagged = report[report["flagged"]]
    if len(flagged):
        print("\n   ⚠ Subgroups flagged for below-average accuracy:")
        print(flagged.to_string(index=False))
    else:
        print("\n   No subgroup flagged below the configured gap threshold.")


if __name__ == "__main__":
    main()
