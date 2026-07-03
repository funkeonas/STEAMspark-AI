"""Synthetic learner-interaction data for demos and tests.

No real child data is used anywhere in this repository. This module
generates a synthetic dataset that mimics the *shape* of interaction
logs (response time, hint usage, correctness, language, and a
support-need flag) so the engine and evaluation code can be exercised
end-to-end without any real or sensitive data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

LANGUAGES = ["english", "yoruba", "pidgin"]


def generate_synthetic_dataset(n_samples: int = 600, seed: int = 7) -> pd.DataFrame:
    """Generate a synthetic dataset of learner interactions.

    Each row represents one exercise attempt. Columns:
        response_time_s   : float, seconds taken to respond
        hints_used         : int, number of hints requested (0-3)
        prior_accuracy      : float in [0, 1], rolling accuracy so far
        language            : one of LANGUAGES
        support_need_flag   : 1 if the learner has a registered support
                               need (e.g. a communication difference),
                               else 0. Used only for *disaggregated
                               evaluation*, never as a model input —
                               see engine.py for why.
        correct             : 1 if the learner answered correctly, else 0
                               (the label the engine tries to predict
                               ahead of time, to decide difficulty).

    The generator deliberately makes the relationship between
    response_time and correctness *weaker* for the support_need_flag=1
    group, to simulate the real-world risk that response-time-based
    heuristics are less reliable for some learners. This is what
    bias_eval.disaggregated_accuracy is designed to catch.
    """
    rng = np.random.default_rng(seed)

    support_need_flag = rng.binomial(1, 0.3, size=n_samples)
    language = rng.choice(LANGUAGES, size=n_samples, p=[0.5, 0.35, 0.15])
    prior_accuracy = np.clip(rng.normal(0.65, 0.15, size=n_samples), 0, 1)
    hints_used = rng.poisson(0.8, size=n_samples).clip(0, 3)

    # Response time is noisier and less predictive for the support-need
    # group -- this is the synthetic "bias trap" the bias_eval module
    # should surface, not hide.
    base_time = rng.normal(12, 4, size=n_samples)
    extra_noise = np.where(support_need_flag == 1,
                            rng.normal(6, 5, size=n_samples),
                            rng.normal(0, 1.5, size=n_samples))
    response_time_s = np.clip(base_time + extra_noise, 2, 60)

    # True latent skill drives correctness; response time is a weaker
    # signal of it for the support-need group.
    skill_signal = (
        0.6 * prior_accuracy
        - 0.15 * hints_used
        + np.where(support_need_flag == 1, 0.02, 0.05) * (20 - response_time_s)
        + rng.normal(0, 0.15, size=n_samples)
    )
    prob_correct = 1 / (1 + np.exp(-6 * (skill_signal - 0.3)))
    correct = rng.binomial(1, prob_correct)

    return pd.DataFrame({
        "response_time_s": response_time_s,
        "hints_used": hints_used,
        "prior_accuracy": prior_accuracy,
        "language": language,
        "support_need_flag": support_need_flag,
        "correct": correct,
    })
