# Learning analytics prototype

This repository tests how assessment results and learner information can help estimate learning in arithmetic. The current model treats concept mastery as something we cannot observe directly. It uses test results and other evidence to estimate whether a learner has mastered each concept.

The wider goal is to use evidence across concepts to judge progress through the course, much as schools use assessment evidence before awarding qualifications. This repository does not yet combine concept estimates into one course-mastery result or set a certificate threshold. Those rules need to be defined and tested.

The repository uses fictional learners and generated answers. It is for checking model logic and assumptions, not for making claims about real learners.

## Current model

`mastery_bn.py` is the active concept-level latent-mastery model. For each learner and concept, it considers two possible states: mastered and not mastered. It compares the learner's assessment score with expected response patterns under each state, then updates the estimated chance of mastery.

The model uses these provisional response assumptions:

- For a mastered concept, `Beta(8, 2)` gives an average correct-response rate of 0.80.
- For a not-mastered concept, `Beta(9, 11)` gives an average correct-response rate of 0.45.

The starting mastery estimate uses learner familiarity and, for addition only, an education prior when available. If neither is available, it uses prerequisite evidence; a root concept without evidence starts at 0.50. These values are assumptions for the synthetic prototype, not measurements from real learners.

Each attempt has its own score and denominator. A retest does not add its questions to the previous test. Earlier attempts remain in history, and the latest concept estimate carries forward between assessment blocks. Strong evidence on an advanced concept can flag weak prerequisite evidence for a retest.

The action policy is based on the current test score:

| Current score | Band | Leading recommendation |
|---|---|---|
| 80% or higher | `mastered` | Proceed |
| 50% to below 80% | `passed` | More practice |
| 30% to below 50% | `weak` | View a summary first; full review is optional |
| Below 30% | `very_weak` | Review the course first |

These recommendations do not restrict learner choices. Learners can choose any combination of `retake_test`, `view_summary` and `review_course`. A score band is an action rule; it does not make the estimated hidden mastery state certain.

## From concept mastery to course mastery

The active model estimates mastery one concept at a time. It does not yet combine those estimates into an overall course-mastery decision. A course-level rule needs to state which concepts are required, how prerequisites matter and what evidence meets the course standard.

A certificate is a useful example of an evidence-based achievement decision. This prototype has not been tested or approved for awarding certificates.

## Data and evidence

`synthetic_mvp.py` creates fictional learner profiles, familiarity ratings and question-level assessment results. Hidden simulator mastery labels are stored separately. The model must not use those labels; they are used only to evaluate predictions after inference.

The current tests check score boundaries, prior updates, prerequisite flags, sequential carry-forward and synthetic-data generation. Passing tests shows that selected code rules work as written. It does not prove that the assumptions are right or that the model identifies real mastery accurately.

The saved synthetic results are not evidence about real learners, teaching effects or certificate readiness. They show how the code behaves on generated data built from stated assumptions.

## Preliminary synthetic diagnostics

The notebook compares prior choices on 10 held-out simulated learners across 120 learner-concept pairs. In its informative-familiarity scenario, the combined prior's Brier score was 0.1732 before baseline scores and 0.1606 after them; the neutral prior scored 0.2500 and 0.2231. A Brier score is the average squared gap between an estimated mastery probability and the simulator's hidden 0/1 label. Lower is better.

These are results from one synthetic split, and the simulator makes informative familiarity depend on hidden baseline mastery. They prove nothing about real learners or the correctness of these priors. The full methods, results and caveat are in [`docs/latent-mastery-prior-experiments.md`](docs/latent-mastery-prior-experiments.md).

## Run the model and tests

The active Python code uses the standard library and needs Python 3.10 or newer.

```bash
python3 synthetic_mvp.py --seed 123 --learners 50 --output-dir data/synthetic --familiarity-scenario informative
python3 mastery_bn.py --data-dir data/synthetic
python3 track_b_prior_experiments.py --data-dir data/synthetic
python3 -m unittest discover -v
```

The saved test run is in [`results/test_results.txt`](results/test_results.txt). Prior experiments use learner-held-out comparisons and keep hidden labels separate from model inputs.

To run the notebook, install its separate dependencies and launch Jupyter from the repository root:

```bash
python3 -m pip install -r requirements-notebook.txt
jupyter lab
```

Open [`notebooks/latent_mastery_prior_experiments.ipynb`](notebooks/latent_mastery_prior_experiments.ipynb). It reads the existing synthetic data and rewrites `data/synthetic/track_b_prior_ablation.csv`.

## Repository map

- `mastery_bn.py` — active concept-level latent-mastery model.
- `synthetic_mvp.py` — fictional learner and assessment-data generator.
- `bayesian_mvp.py` — Beta(1,1) response-rate baseline for comparison; not a mastery model.
- `track_b_prior_experiments.py` — prior and response-assumption experiments for the active model.
- `notebooks/latent_mastery_prior_experiments.ipynb` — notebook diagnostics for priors and response assumptions.
- `requirements-notebook.txt` — packages needed only for the notebook.
- `tests/`, `test_*.py` — active automated tests.
- `docs/current-bayesian-network.md` — model assumptions, actions and current limits.
- `docs/latent-mastery-prior-experiments.md` — plain-language summary of synthetic notebook results.
- `results/test_results.txt` — saved test evidence.
- `version-1/` — superseded earlier prototypes and exploratory work.
- `version-3/` — archived response-probability experiment, reports, notebook and generated outputs. It is not part of the active workflow.
