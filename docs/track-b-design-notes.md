# Track B implementation notes

The repository now contains two explicitly separated experiments.

## Track A: Beta evidence baseline

`bayesian_mvp.py` starts every learner/concept pair with `Beta(1,1)` and updates the observed correct-response rate. Its output is a response-probability evidence benchmark. It should not be interpreted as a posterior probability of latent mastery.

## Track B: latent-mastery model

`mastery_bn.py` estimates a latent mastery probability using:

\[
K_{i,c}\in\{0,1\}
\]

for learner `i` and concept `c`, with a mastery-conditioned assessment likelihood:

\[
\theta_M\sim\operatorname{Beta}(8,2),
\qquad
\theta_{\neg M}\sim\operatorname{Beta}(9,11).
\]

The prior means are 0.80 and 0.45 respectively. For an observed score of `x` correct out of `n`, Track B computes the Beta-binomial marginal likelihood under each latent state and applies Bayes' rule to `P(K=1)`.

The starting prior is selected as follows:

1. concept-specific familiarity and education are averaged when both are available;
2. otherwise familiarity is used, where `unfamiliar`, `vaguely_familiar`, `familiar`, and `confident` map to 0.15, 0.35, 0.60, and 0.80;
3. otherwise the configured education prior is used;
4. prerequisite-informed prior using an independence approximation;
5. neutral root prior 0.50 when no other information is available.

This keeps the source of each prior auditable and makes the ablation experiment interpretable. Education keys match the generated cohort labels: `primary`, `lower_secondary`, `upper_secondary`, `undergraduate`, `postgraduate`, and `adult_continuing_education`.

Later evidence blocks use the previous concept posterior as the next prior. Earlier attempts remain in the output history; they are not deleted when a retest occurs.

`Beta(1,1)` remains the neutral prior for the Track A response-probability baseline when no information is available. Track B uses weakly informative conditional Beta priors because identical neutral conditional priors would make the mastery states observationally indistinguishable. These calibration assumptions are explicit and can be replaced with estimates from real assessment data.

## Action policy

The score band is derived from the observed score and produces available options:

- `strong` (80%+): continue or optional extension;
- `ready` (70–<80%): practice, view summary, or retake;
- `progressing` (50–<70%): practice, view summary, or retake;
- `developing` (30–<50%): view summary or review course;
- `very_low` (<30%): review course or view summary.

These are options, not forced actions. A future learner-interaction table should record the selected action separately from the options offered.

When a strong advanced concept exposes a weak prerequisite, the prerequisite row is marked with `prerequisite_gap_flag=true`, records the advanced evidence in `prerequisite_gap_evidence`, and receives `retake_test` in its available actions.

## Retest timing and graph traversal

Retest recommendations are generated at the evidence block where they first become justified. A current strong advanced result is compared with the latest earlier result for each graph ancestor; same-block prerequisite evidence is not treated as earlier evidence. Each learner/prerequisite pair is flagged at most once. The model traverses all graph ancestors instead of using hard-coded prerequisite pairs. For example, a strong division posterior can expose a weak multiplication, fractions, or decimals ancestor.

## Synthetic-data corrections

Question difficulty now affects simulated correctness: introductory, standard, and challenging questions shift the response probability. Baseline score bands also affect the later learning-response parameter, so the causal link is present in the simulator rather than only being descriptive metadata.

Baseline latent mastery is generated from learner skill and prerequisite context. Familiarity is then sampled conditionally on that hidden baseline state with noise and `not_sure`, and baseline responses are generated from the state-conditioned response assumptions with additional skill/difficulty variation. These synthetic relationships remain assumptions for testing. They are not empirical estimates and must be recalibrated with real assessment data.

## Prior-ablation experiment

Run the learner-held-out comparison with:

```bash
python3 track_b_prior_experiments.py --data-dir data/synthetic
```

The output compares neutral, familiarity-only, education-only, and combined/prerequisite-informed priors. It also includes compressed and expanded familiarity mappings, diffuse and concentrated conditional response-rate Beta priors, prior-only and post-baseline metrics, calibration bins, response-rate predictive checks, and informative/uninformative/misleading/permuted-rating sanity scenarios. The split is by learner, not by question, and all labels come from the evaluation-only synthetic truth file. Results are simulator diagnostics rather than evidence of real-world prior validity.
