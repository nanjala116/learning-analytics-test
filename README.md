# Learning Analytics Prototype — Version 2

This is the active Python prototype for the arithmetic learning-analytics work. The working model is a concept-level Bayesian network that estimates latent mastery, carries evidence forward across assessment blocks, and uses prerequisite relationships to flag retest actions. Earlier λ = 0.25 Prolog work and other superseded exploratory files are preserved under [`version-1/`](version-1/); they are not part of the active Python workflow.

## Start here

| If you need to… | Open / run |
|---|---|
| Understand the current model and assumptions | [`docs/current-bayesian-network.md`](docs/current-bayesian-network.md) |
| Run the current Bayesian network | `python3 mastery_bn.py --data-dir data/synthetic` |
| Compare Version 3 with Track B | `python3 compare_v3_track_b.py --data-dir data/synthetic` |
| Explore Version 3 kappa and prior encodings | [`notebooks/version_3_kappa_prior_experiments.ipynb`](notebooks/version_3_kappa_prior_experiments.ipynb) |
| Regenerate the synthetic cohort | `python3 synthetic_mvp.py --seed 123 --learners 50 --output-dir data/synthetic --familiarity-scenario informative` |
| Run prior and response-likelihood experiments | `python3 track_b_prior_experiments.py --data-dir data/synthetic` |
| Run all tests | `python3 -m unittest discover -v` |
| Review recorded test evidence | [`results/test_results.txt`](results/test_results.txt) |
| Find archived prototype and exploratory artifacts | [`version-1/README.md`](version-1/README.md) |

## Current model and priors

`mastery_bn.py` estimates a latent state, `K` = mastered or not mastered, for each learner and concept. It uses Beta-binomial marginal likelihoods to compare the score evidence under two conditional response-rate models:

- If the concept is mastered: `θ_M ~ Beta(8,2)`, with mean correct-response rate 0.80.
- If it is not mastered: `θ_not-M ~ Beta(9,11)`, with mean correct-response rate 0.45.

The starting probability `P(K=1)` is separate from those response-rate distributions. Familiarity ratings map to provisional mastery priors of 0.15 (`unfamiliar`), 0.35 (`vaguely_familiar`), 0.60 (`familiar`) and 0.80 (`confident`). Where an education prior is configured, familiarity and education are averaged equally when both exist; otherwise the available source is used. If neither profile source is available, the model uses prerequisite evidence, then a neutral root prior of 0.50.

`bayesian_mvp.py` is retained as a simple comparison baseline: it estimates a correct-response rate with `Beta(1,1)`. It is **not** the latent-mastery network and its posterior mean must not be described as the probability that a learner has mastered a concept. The distinction between the two models is documented in the model notes.

All prior values and response-rate distributions are provisional synthetic-MVP assumptions—not estimates validated on real learners. See the model notes for the full prior source order, action logic and caveats.

The action policy uses the current assessment score: at least 80% is `mastered` (proceed); 50% to below 80% is `passed` (recommend more practice); 30% to below 50% is `weak` (summary first, full review optional); below 30% is `very_weak` (full course review first). These are leading recommendations, not restrictions: `retake_test`, `view_summary` and `review_course` remain available for learners to combine. A retest score is a new attempt rather than added to the current attempt's denominator.

## Repository map

### Active Python code

- [`mastery_bn.py`](mastery_bn.py) — the current concept-mastery model: concept graph, profile/prerequisite priors, Beta-binomial update, sequential carry-forward, score actions and one-time prerequisite retest triggers.
- [`synthetic_mvp.py`](synthetic_mvp.py) — seeded generator for 50 fictional learners, concept familiarity ratings, question-level assessment responses and an evaluation-only hidden-mastery file. Familiarity is a noisy signal of baseline hidden mastery; scenario choices do not change the assessment outcomes.
- [`bayesian_mvp.py`](bayesian_mvp.py) — separate `Beta(1,1)` response-rate evidence baseline for comparison; not the latent-mastery model.
- [`compare_v3_track_b.py`](compare_v3_track_b.py) — learner-held-out, prequential response-prediction comparison with resource activity disabled.
- [`track_b_prior_experiments.py`](track_b_prior_experiments.py) — learner-held-out prior comparisons, informative/uninformative/misleading/permuted rating scenarios, familiarity-mapping sensitivity, and conditional response-Beta concentration sensitivity.
- [`tests/`](tests/) — unit tests for the generator, baseline, BN, graph retest logic and experiments.

### Data and generated results (`data/synthetic/`)

| File | What it contains | How to use it |
|---|---|---|
| `learners.csv` | Fictional learner survey/profile fields | Observable model input |
| `familiarity.csv` | One noisy self-rating per learner and concept | Observable model input |
| `assessments_observed.csv` | Question-level correct/incorrect observations, assessment block and concept mapping | Observable model input |
| `metadata.json` | Seed, cohort size, familiarity scenario and generator metadata | Reproduction/context |
| `ground_truth_evaluation_only.csv` | Simulator hidden skill/mastery labels | **Evaluation only; never pass to inference** |
| `mastery_bn_posteriors.csv` | Current model's prior/posterior, score band, action options and graph-gap flags | Output of `mastery_bn.py` |
| `mastery_bn_retest_recommendations.csv` | One-time learner/prerequisite retest recommendations with trigger and evidence blocks | Output of `mastery_bn.py` |
| `track_b_prior_ablation.csv` | Held-out metrics for prior, rating-signal and response-Beta sensitivity variants | Output of `track_b_prior_experiments.py` |
| `mastery_posteriors.csv` | Sequential response-rate posterior means from the `Beta(1,1)` baseline | Output of `bayesian_mvp.py`; comparison only |
| `retest_recommendations.csv` | Baseline model's simple retest suggestions | Output of `bayesian_mvp.py`; comparison only |
| `v3_track_b_response_predictions.csv` | Held-out question-level predictions from Version 3 and Track B | Output of `compare_v3_track_b.py` |
| `v3_kappa_prior_results.csv` | Overall held-out metrics for Version 3 kappa/prior configurations and Track B reference | Output of the experiment notebook |
| `v3_kappa_prior_block_results.csv` | Held-out metrics by assessment block for the same configurations | Output of the experiment notebook |
| `v3_familiarity_weight_results.csv` | Overall held-out metrics for Version 3 familiarity weights and kappa values | Output of the extended experiment notebook |
| `v3_familiarity_weight_block_results.csv` | Held-out metrics by assessment block for familiarity-weight configurations | Output of the extended experiment notebook |

The generator and model commands below consume only the observable CSVs. The experiment runner reads hidden mastery only to score predictions after fitting/updating; it never supplies those labels to prior construction or inference. All reported experiment results are simulator diagnostics and do not establish real-world validity.

## Setup and dependencies

The active project uses Python 3.10 or newer and Python's standard library only. No third-party packages or `pip install` are needed. There are no additional runtime dependencies for the active Python models. The archived Version 1 Prolog prototype requires SWI-Prolog; it is not required for Version 2.

Check Python:

```bash
python3 --version
```

## Reproduce the active outputs

From the repository root:

```bash
# 1. Generate the seeded synthetic inputs (default familiarity mode is informative).
python3 synthetic_mvp.py --seed 123 --learners 50 --output-dir data/synthetic --familiarity-scenario informative

# 2. Run the latent-mastery Bayesian network.
python3 mastery_bn.py --data-dir data/synthetic

# 3. Run held-out prior and likelihood sensitivity experiments.
python3 track_b_prior_experiments.py --data-dir data/synthetic

# 4. Optionally run the separate Beta(1,1) response-rate baseline.
python3 bayesian_mvp.py \
  --input data/synthetic/assessments_observed.csv \
  --output data/synthetic/mastery_posteriors.csv \
  --recommendations data/synthetic/retest_recommendations.csv
```

The generator also accepts `--familiarity-scenario uninformative`, `misleading` or `permuted` for generator sanity checks. The experiment runner expects the saved source cohort to have been generated in `informative` mode and creates controlled alternative rating scenarios while holding assessment outcomes fixed.

## Run tests

```bash
python3 -m unittest discover -v
```

This runs the current Python tests from `tests/`. The older Prolog test suite and its λ = 0.25 assumptions are archived in `version-1/` and are not part of the active Version 2 test command.

## Version 3: simpler sequential Beta-Binomial model

Version 3 is the recommended simplified model to test alongside the older tracks. It is a sequential Beta-Binomial model whose prior mean is informed by the prerequisite DAG. It is not yet a conventional joint Bayesian network. Its one continuous parameter per learner and concept is the chance of answering a representative question correctly. It is a response-probability/readiness estimate, not automatically a probability of mastery.

```bash
python3 mastery_v3.py --data-dir data/synthetic
```

The model converts one prior mean into `Beta(alpha,beta)` with `kappa=10`, updates it with the standard correct/total score, and carries the posterior forward. Ordinary assessment blocks carry posterior `alpha,beta` forward cumulatively. A boolean resource activity is an intervention transition: it shifts the previous posterior mean on the logit scale and resets the transition prior to `kappa=10`. Direct prerequisite posterior means influence the child prior mean. There is no separate hidden mastered/not-mastered node or separate conditional response-rate distribution in Version 3.

The Binomial update assumes that questions in one learner/concept/block are comparable and share one success probability. The synthetic generator varies question difficulty, so this is an explicit approximation for the MVP. A later item-difficulty model can be compared separately.

The command writes `data/synthetic/mastery_v3_posteriors.csv`, including prior/posterior means, Beta parameters, posterior uncertainty, resource activity, prior source, score band and available actions. The synthetic cohort has 50 learners, 45-question baseline/final assessments, 20-question formative or retest blocks, varied score trajectories, concept familiarity, learner background and resource activity. Hidden mastery is kept separate and is used only for synthetic evaluation.

Version 3 is separate from the Version 1-style `bayesian_mvp.py` response-probability baseline and Version 2 Track B latent-mastery model. Earlier implementations remain available for comparison.

## Compare Version 3 with Track B

Run the first focused comparison with:

```bash
python3 compare_v3_track_b.py --data-dir data/synthetic --seed 123 --test-fraction 0.20
```

The experiment uses the same synthetic assessment responses for both models. It holds out learners rather than individual questions. For each held-out learner, each assessment block is predicted before that block updates the model. This is a prequential response-prediction test.

The Version 3 prior concentration is documented as `kappa=10`. Resource activity is ignored in both models for this comparison. This keeps the first comparison focused on the prior structure and probabilistic update. The split is used for evaluation; no model parameters are fitted on the training learners yet.

The command writes question-level predictions to `data/synthetic/v3_track_b_response_predictions.csv` and summary metrics to [`docs/version-3-track-b-response-comparison.md`](docs/version-3-track-b-response-comparison.md). It reports Brier score, log loss and accuracy at a 0.5 prediction threshold. Lower Brier score and log loss are better. Higher accuracy is better.

## Explore kappa and prior encodings in a notebook

Open [`notebooks/version_3_kappa_prior_experiments.ipynb`](notebooks/version_3_kappa_prior_experiments.ipynb) to compare Version 3 with `kappa` values of 2, 5, 10 and 20. The notebook tests neutral, familiarity, education and combined prior encodings. It reuses the same 10 held-out learners, disables resource activity, displays ranked metric tables, and plots heatmaps, kappa curves, block-level Brier scores and calibration.

The executed notebook writes `v3_kappa_prior_results.csv` and `v3_kappa_prior_block_results.csv` under `data/synthetic/`. It also tests a familiarity weight `w_F` from 0 to 1. When both familiarity and education are available, the profile mean is `w_F*familiarity + (1-w_F)*education`. When only familiarity is available, it is shrunk toward the neutral mean of 0.50. On the current synthetic split, `w_F=0` with `kappa=10` gives the best Version 3 Brier and log-loss result. This favors the education/neutral side of the prior under this experiment. The weight is not calibrated yet.
