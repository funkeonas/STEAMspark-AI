# STEAMSpark AI (prototype)

A small, safety-conscious adaptive tutoring engine, built as a reference
implementation of the architecture described in the *STEAMSpark AI*
technical work sample (submitted as part of a Singapore AI Safety
Fellowship application by TechTheSpecials / STEAMSpark Foundation).

This is **not** a production EdTech product and uses **no real learner
data** — everything here runs on a synthetic dataset generated at
runtime. The goal of this repo is to demonstrate, in runnable code, the
specific safety and bias-mitigation ideas described in the written
proposal:

| Idea from the proposal | Where it lives in this code |
|---|---|
| AI only sequences pre-approved content, never generates it | `engine.py` predicts a **difficulty level**, not content |
| Low-confidence predictions fall back to a safe default | `safety.py::apply_safety_gate` |
| Every recommendation needs human (facilitator) approval | `facilitator.py::FacilitatorGate` |
| Evaluation disaggregated by subgroup, not just aggregate accuracy | `bias_eval.py::disaggregated_accuracy` |
| Support-need status is never used as a predictive input | `engine.py::FEATURE_COLUMNS` excludes it; `data.py` documents why |

## Project structure

```
steamspark-ai/
├── src/steamspark/
│   ├── __init__.py
│   ├── data.py          # synthetic dataset generator
│   ├── engine.py         # AdaptiveEngine: difficulty prediction + confidence
│   ├── safety.py          # fail-safe / confidence-threshold gate
│   ├── facilitator.py      # human-in-the-loop approval gate
│   └── bias_eval.py         # disaggregated (per-subgroup) evaluation
├── tests/                    # pytest unit tests for each module
├── examples/demo.py            # runnable end-to-end walkthrough
├── requirements.txt
└── pyproject.toml
```

## Quickstart

```bash
git clone https://github.com/<your-username>/steamspark-ai.git
cd steamspark-ai
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Run the end-to-end demo
python examples/demo.py

# Run the test suite
pytest -v
```

## What the demo shows

Running `python examples/demo.py` will:

1. Generate a synthetic dataset of 500 exercise attempts (no real data).
2. Train the adaptive engine to predict correctness from response time,
   hints used, and prior accuracy.
3. Produce one difficulty recommendation for a synthetic learner,
   including a confidence score.
4. Route that recommendation through a `FacilitatorGate` — it is not
   considered "live" until a human approves it.
5. Run a disaggregated accuracy report across language and support-need
   subgroups, and flag any subgroup whose accuracy falls meaningfully
   below the overall average.

## Why the design looks the way it does

Two decisions in this codebase are deliberate, not incidental:

- **The model predicts a single narrow quantity (likely correctness),
  not free-form content.** This keeps the AI's role auditable and
  removes an entire class of generative-model failure modes from the
  child-facing surface.
- **`support_need_flag` is a label used only for post-hoc evaluation,
  never a model feature.** Using it as an input would let the model
  learn shortcuts tied to disability status. Keeping it out of the
  feature set — and instead using it exclusively in
  `disaggregated_accuracy` — makes it possible to check *whether* the
  model is failing that subgroup without giving the model any way to
  treat that subgroup differently by design.

## Relationship to the written work sample

This code is a companion artifact to a 3-page technical document
(`STEAMSpark_AI_Technical_Work_Sample.docx`) covering system
architecture, ethical considerations, privacy, and safety measures for
a full inclusive-EdTech deployment. This repository implements a
minimal, runnable slice of that architecture — the adaptive engine, the
safety gate, and the bias-evaluation logic — to demonstrate the ideas
in working code rather than only in prose.

## License

MIT — see [LICENSE](LICENSE).
