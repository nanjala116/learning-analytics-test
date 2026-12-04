# Arithmetic Learning Prototype

A small SWI-Prolog prototype for prerequisite-aware learning paths. It separates concept relationships from path generation and includes basic tests.

## Requirements

- SWI-Prolog 9.x (the script uses standard Prolog plus SWI-Prolog's `plunit` test library)

## Run the tests

```bash
swipl -q -s estimate_mastery.pl -g run_tests -t halt
```

## Try a query interactively

```bash
swipl -s arithmetic_path.pl
```

Then query, for example:

```prolog
?- learning_path(division, [addition, multiplication], Path).
?- next_concept_to_learn(division, [counting_and_number_sense, place_value, number_types], Concept).
```

The prototype now includes prerequisite-aware path generation, synthetic data, and a simple probabilistic score-based mastery estimator. The estimator is an approximate baseline, not exact Bayesian-network inference.

## MVP implementation slice: 50 learners and Beta evidence updates

The pre-coding design is recorded in [`docs/pre-coding-report.md`](docs/pre-coding-report.md). The first Python implementation slice preserves the Prolog concept layer and adds a reproducible event-indexed synthetic cohort:

- exactly 50 learners with varied observable backgrounds; no archetype label is supplied to inference;
- score bands derived from observed baseline and later assessment scores;
- concept-specific familiarity records;
- 45-question comprehensive baseline and final parallel forms;
- 20-question formative assessments and targeted retests;
- question-level observed responses with concept and question-category labels;
- a separate ground-truth file for evaluation only;
- a transparent sequential Beta-Bernoulli evidence updater using `Beta(1,1)`;
- a retest recommendation when strong advanced evidence coexists with a weak prerequisite estimate.

Generate the cohort from the repository root:

```bash
python3 synthetic_mvp.py --seed 123 --learners 50 --output-dir data/synthetic
```

Run the first evidence updater:

```bash
python3 bayesian_mvp.py \
  --input data/synthetic/assessments_observed.csv \
  --output data/synthetic/mastery_posteriors.csv \
  --recommendations data/synthetic/retest_recommendations.csv
```

Run the Python MVP tests:

```bash
python3 -m unittest -v test_mvp.py
```

The current updater calculates a concept-level posterior mean using:

```text
posterior_mean = (alpha + correct) / (alpha + beta + total)
```

It starts each learner/concept with `alpha=1`, `beta=1` and carries the resulting posterior parameters into the next evidence block. This is deliberately transparent and should be treated as a Beta-Bernoulli evidence baseline. It is not yet the final latent mastery network with learned response parameters, logistic assessment features, or a full hierarchical prior.

`ground_truth_evaluation_only.csv` contains simulator labels and must not be provided to inference. It exists only to evaluate recovery of synthetic states. `learners.csv`, `familiarity.csv`, and `assessments_observed.csv` represent the observable inputs.

## Track B: latent-mastery Bayesian network

`mastery_bn.py` is the separate Track B model. Unlike `bayesian_mvp.py`, it estimates `posterior_mastery` using:

- concept-specific familiarity and education priors;
- prerequisite-informed priors through the course graph;
- Beta response-rate priors `Beta(8,2)` conditional on mastery and `Beta(9,11)` conditional on non-mastery;
- Beta-binomial marginal likelihoods for observed correct/total scores;
- event-indexed posterior carry-forward;
- graph-traversed ancestor retest recommendations;
- explicit action options for each score band.

Run it with:

```bash
python3 mastery_bn.py --data-dir data/synthetic
```

It writes `mastery_bn_posteriors.csv` and `mastery_bn_retest_recommendations.csv`. The original Beta updater remains available as a clearly labeled response-probability benchmark.

### Compare Track B prior choices

Run the reproducible learner-held-out prior experiment with:

```bash
python3 track_b_prior_experiments.py --data-dir data/synthetic
```

This writes `track_b_prior_ablation.csv`, comparing neutral, familiarity-only, education-only, and combined/prerequisite-informed priors. It also evaluates compressed and expanded familiarity mappings, diffuse and concentrated conditional response-rate Beta priors, prior-only versus post-baseline Brier/log-loss/accuracy and calibration-bin results, response-rate checks, and controlled informative/uninformative/misleading/permuted-rating sanity scenarios. The synthetic hidden mastery labels are used only for evaluation.

### Score bands

Learners are not assigned fixed personas. The simulator derives a band from each observed score: `very_low` (0–<30%), `developing` (30–<50%), `progressing` (50–<70%), `ready` (70–<80%), or `strong` (80%+). The baseline band influences the simulated learning response and later score probabilities, while the band itself is calculated from observed performance rather than provided as a learner feature.

## Generate synthetic learner and quiz data

Generate 20 fictional learners, with three randomized quiz items per concept:

```bash
swipl -q -s simulate_students.pl -g "write_synthetic_csv('synthetic_students.csv',20),halt"
```

For repeatable output while testing, set a random seed first:

```bash
swipl -q -s simulate_students.pl -g "set_random(seed(123)),write_synthetic_csv('synthetic_students.csv',20),halt"
```

The CSV includes age, education level, learning goal, prior math exposure, study hours, a **concept-specific** familiarity rating, concept-level correct/total answers, and `hidden_mastery`. Each concept row gets its own rating on `unfamiliar`, `vaguely_familiar`, `familiar`, `confident`, or `not_sure`; there is no single global confidence value. The survey values are synthetic and are not currently used to generate hidden mastery. `hidden_mastery` is simulator ground truth for evaluation and must not be given to the estimator.

Run the path, simulator, and estimator tests together with:

```bash
swipl -q -s estimate_mastery.pl -g run_tests -t halt
```

## Estimate mastery and evaluate against simulation truth

Evaluate on 20 reproducibly generated learners:

```bash
swipl -q -s estimate_mastery.pl -g "set_random(seed(123)),evaluate_synthetic(20,Accuracy,Brier),format('Accuracy=~3f Brier=~3f~n',[Accuracy,Brier]),halt"
```

The estimator uses each concept's latest correct/total score to update a mastery probability. It forms a survey-informed starting prior for rated concepts and a prerequisite-informed prior where the survey has no applicable rating. `diagnostic_for_target/4` reports confidence for the target, its prerequisites, and potential gaps. `score_policy_actions/2` separately returns the available action options for the learner's current score bands.

The current dependency calculation uses an independence approximation when combining uncertain parent probabilities. The generator and estimator intentionally share provisional probabilities, so good synthetic evaluation results only show that the pipeline is internally consistent. They do not validate real-world mastery probabilities; use real pilot data and separately calibrated assumptions for that.

### Conditional response uncertainty

Track B represents response-rate uncertainty with `Beta(8,2)` conditional on mastery and `Beta(9,11)` conditional on non-mastery. Observed correct/total scores are evaluated with Beta-binomial marginal likelihoods, then combined with the learner/concept mastery prior. These are transparent calibration assumptions for the synthetic MVP, not empirical estimates.

`diagnostic_for_target(Target, Attempts, Survey, Diagnostic)` returns a target confidence, confidence labels for prerequisite ancestors, and a list of prerequisites with posterior below 0.50 tagged `potential_gap`. Confidence is the BN posterior expressed as a percentage; it should be presented as the model's current estimate, not a guarantee of mastery. Score-band actions remain a separate policy.

Example query:

```prolog
?- diagnostic_for_target(division, Attempts, Survey, Diagnostic).
```

## Score-based action policy

`score_policy_actions/2` accepts attempts in the form `attempt(Concept,Correct,Total)`, listed oldest first. It retains earlier attempts as history but uses only the latest attempt per concept for the current score and action. Its integer-percent bands are:

- 80% and above: mastered; no additional action recommended by this rule.
- 50% to below 80%: passed, but recommend more practice.
- 30% to below 50%: weak; summary first, with full review as an option.
- Below 30%: very weak; full material review first, with concept review also allowed.

If a learner passes an advanced concept while an assessed prerequisite is weak or very weak, the policy retains both results and adds `retake_test` for that prerequisite. This is a review trigger, not an automatic rewrite of BN parameters. Recommendations are lists of available actions; a learner may choose one or a combination.

Example:

```prolog
?- score_policy_actions([attempt(multiplication,2,5),attempt(division,9,10)], Actions).
```

This classifies division as mastered and multiplication as weak, recommends a multiplication summary, and flags a multiplication retest because division was passed. To represent a retake, append a new `attempt/3` for that concept; do not add it to the earlier attempt. For example, `attempt(addition,5,20)` followed later by `attempt(addition,12,20)` means the current addition result is 12/20, while 5/20 remains in the history.

## Questions, assessment attempts, and learner survey

Question-to-concept links are stored as `question_concept(QuestionId,Concept)`. The current file includes one illustrative item per concept; replace these with the actual question bank. For a question that intentionally measures more than one concept, add more than one mapping fact. Responses are recorded per assessment attempt as `assessment_attempt(AttemptId,Sequence,[response(QuestionId,correct|incorrect),...])`. `current_concept_scores/2` maps the answers through the question catalog and selects the highest-sequence attempt that contains evidence for each concept. Earlier attempts remain available as history and are not summed into the current score. A separate final cumulative assessment should be represented as its own assessment type when implemented; it should not overwrite concept-test results.

The survey term is `survey(AgeYears,EducationLevel,PriorMathExposure,[rating(Concept,LikertResponse),...],LearningGoal)`. Responses use `unfamiliar`, `vaguely_familiar`, `familiar`, `confident`, or `not_sure`. Familiarity maps to provisional starting priors 0.15, 0.35, 0.60, and 0.80 respectively; `not_sure` contributes no familiarity prior. Where configured, education priors use the generated stage labels `primary`, `lower_secondary`, `upper_secondary`, `undergraduate`, `postgraduate`, and `adult_continuing_education`. Familiarity and education are averaged when both are available; otherwise familiarity is used, followed by education, prerequisite, and neutral-root fallbacks. These are assumptions to test, not validated population estimates. Age, prior math exposure, and learning goal are recorded but do not yet affect the priors.

## Test evidence and posterior examples

The estimator suite runs the prerequisite-path, simulator, and mastery-estimator regression tests. The latest test commands and pass output are recorded in [`results/test_results.txt`](results/test_results.txt). A numerical regression test locks in the current prior-0.80 results for 0/10, 5/10, and 8/10 assessments.

For an explanation of posterior updating, selected examples for different synthetic learners, and reproducibility commands, see [`results/posterior_demo.md`](results/posterior_demo.md). The full seeded, per-learner/per-concept prior and posterior output is in [`results/posterior_examples.csv`](results/posterior_examples.csv), generated by [`results/generate_posterior_examples.pl`](results/generate_posterior_examples.pl). These results are synthetic illustrations only, not validated predictive performance.
