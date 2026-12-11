# Version 3 design report: a simple sequential Beta-Binomial tutor

## Recommendation

Keep Version 3 alongside the existing models and compare them before replacing anything.

Version 3 is a sequential Beta-Binomial model. A prerequisite directed acyclic graph (DAG) informs the prior mean for each concept. It is not yet a conventional joint Bayesian network with one joint distribution over all learner states.

For learner `i` and concept `c`, the model estimates one continuous parameter:

```text
theta[i,c] = chance that learner i answers a representative question
            about concept c correctly
```

This is a response-probability or readiness estimate. It is not automatically the probability that the learner has mastered the concept. The learner-facing score bands and actions remain a separate policy.

## Why this version is simpler

The earlier Track B model contains a separate mastered/not-mastered state and separate response-rate distributions conditional on that state. Version 3 removes those layers from the primary model.

Version 3 has one probabilistic path:

```text
learner background, familiarity, prerequisites, and resource activity
                              |
                              v
                    prior mean for one concept
                              |
                              v
              theta ~ Beta(alpha, beta)
                              |
                              v
          correct answers ~ Binomial(total, theta)
                              |
                              v
                    posterior estimate of theta
```

The model uses the standard Beta-Binomial conjugate update. The existing Track A and Track B implementations remain available for comparison.

## What the Beta distribution means

The prior is:

```text
theta[i,c] ~ Beta(alpha[i,c], beta[i,c])
```

The prior mean is:

```text
mu[i,c] = alpha[i,c] / (alpha[i,c] + beta[i,c])
```

The concentration value `kappa` controls the prior strength:

```text
alpha[i,c] = kappa * mu[i,c]
beta[i,c]  = kappa * (1 - mu[i,c])
kappa      = alpha[i,c] + beta[i,c]
```

The implementation uses `kappa = 10` by default. The mean says where the prior is centred. The concentration says how much prior evidence that centre represents.

If a learner answers `x` of `n` questions correctly, the standard update is:

```text
posterior alpha = prior alpha + x
posterior beta  = prior beta + (n - x)
posterior mean  = posterior alpha /
                  (posterior alpha + posterior beta)
```

## What the model estimates

The quantity `theta` is the chance of a correct answer on a representative question for the concept. It combines the learner's current evidence and the model's prior information.

A high posterior mean suggests that the learner is likely to answer similar questions correctly. A high posterior uncertainty means that the model has less evidence. These outputs can support readiness recommendations.

The model does not turn `theta` into a binary mastery label. The separate action policy uses the current observed score and posterior uncertainty to offer options such as practice, review, or retesting.

## How prior information is encoded

The model first forms a profile mean from available learner information. Familiarity and education means are averaged when both are present. Prior mathematics exposure then adds a small documented adjustment on the logit scale.

The conceptual prior-mean equation is:

```text
mu[i,c] = logistic(
    b[c]
    + wB * B[i]
    + wF * F[i,c]
    + wR * R[i,c]
    + wP * P[i,c]
)
```

Here:

- `b[c]` is the concept intercept.
- `B[i]` represents learner background.
- `F[i,c]` represents familiarity with the concept.
- `R[i,c]` is the observable resource-activity indicator.
- `P[i,c]` is the prerequisite contribution.
- `wB`, `wF`, `wR`, and `wP` are provisional weights.
- `logistic(z) = 1 / (1 + exp(-z))`.

The expression `logistic(logit(mu))` by itself simply returns `mu`. It is not the intended model equation. The logistic function must receive the intercept and weighted inputs, as shown above.

The current code uses the following simple encodings and assumptions:

| Input | Current encoding | Current assumption |
|---|---|---|
| Familiarity | 0.15, 0.35, 0.60, or 0.80 | Self-report is informative but imperfect. |
| Education | Concept-specific means by education stage | Education gives background information about arithmetic exposure. |
| Prior mathematics exposure | -0.08, 0, or +0.08 on the logit scale | Background has a small effect. |
| Direct prerequisites | Average of available direct-parent posterior means | Parents contribute equally before the 0.35 blend weight. |
| Resource activity | +0.35 on the logit scale at the next block | Reviewing a resource may improve readiness. |
| Concentration | `kappa = 10` | The initial prior represents a moderate amount of effective evidence. |

These are modeling assumptions for the synthetic MVP. They are not causal estimates. In particular, the resource effect is an assumption to test. Resource activity is observed, but the current data do not prove that it caused a later score improvement.

## How prerequisites enter the model

The implementation uses direct prerequisites only. For concept `c`, let `m[i,p]` be the latest posterior mean for a direct prerequisite `p`.

```text
parent_mean = average of m[i,p] over available direct prerequisites
prior_mean  = (1 - 0.35) * profile_mean
              + 0.35 * parent_mean
```

For a root concept with no available prerequisite evidence, the profile mean is used. This keeps the calculation easy to inspect. It also avoids counting the same ancestor through several paths.

The prerequisite structure is therefore a DAG-informed prior mechanism. The model does not currently define a single joint distribution over every concept and learner state.

## How evidence carries forward

The MVP represents time as ordered evidence blocks rather than calendar time. The baseline is the first block. Formative assessments, retests, resource activity, and the final assessment are later blocks.

The current policy is:

1. **Ordinary assessment block:** carry the previous posterior alpha and beta forward unchanged.
2. **New score:** add the current correct answers to alpha and the current incorrect answers to beta.
3. **Resource activity:** treat the activity as an intervention transition. Start from the previous posterior mean, add the documented activity effect on the logit scale, and rebuild alpha and beta using `kappa = 10`.
4. **Later score:** update those transition parameters with the new score.
5. **Retest:** treat the retest as a new evidence block. Keep the earlier attempt in the history and add the new evidence through the sequential update.

This means ordinary assessment evidence is cumulative. Resource activity changes the assumed mean and resets the effective concentration to the documented transition value. That reset is deliberate and should be tested against alternatives such as full cumulative carry-forward, evidence discounting, or a separately calibrated learning transition.

The current code does not claim that a resource caused a gain. It encodes a testable transition assumption so that the effect can be compared with a no-activity or no-transition condition.

## The Binomial assessment assumption

The score update treats the questions for one learner, concept, and block as comparable trials that share one success probability:

```text
correct count | theta ~ Binomial(total questions, theta)
```

The synthetic generator varies question difficulty. Therefore, Version 3 is an approximation when it aggregates those questions into one count. The score is still useful for an MVP, but the Binomial assumption is not exact for heterogeneous questions.

A later version could account for difficulty in one of three ways:

- stratify questions into difficulty groups and update each group separately;
- use a question-level logistic model with difficulty as a predictor;
- use an item-response model with item difficulty and learner ability.

Those extensions should be compared using the same learner splits and evaluation metrics. They should not be mixed into Version 3 without a separate model definition.

## Readiness and score-band actions

The posterior mean estimates likely performance on representative questions. Posterior standard deviation describes remaining uncertainty.

The learner-facing policy remains separate:

- high posterior mean and low uncertainty: continue or take an extension;
- high posterior mean and higher uncertainty: practise or retest;
- lower posterior mean: review the concept or its prerequisites;
- strong advanced score with weak prerequisite evidence: recommend prerequisite review or retesting.

The observed score band is also retained. It is derived from the current score rather than assigned as a learner type. Actions are recommendations, not a second probabilistic mastery state.

## Comparison plan

Run Version 3 and Track B on the same synthetic learners, assessment blocks, and held-out splits. Compare:

- calibration of posterior means against hidden simulator labels;
- Brier score and log loss where binary evaluation labels are defined;
- accuracy at a declared readiness threshold;
- calibration by score band and assessment block;
- stability after baseline, formative, retest, and final evidence;
- sensitivity to familiarity, education, prerequisite, activity, and `kappa` assumptions.

The hidden simulator labels are used only after inference to evaluate predictions. They are not passed into prior construction or posterior updating.

## Commands

Generate the synthetic inputs if needed:

```bash
python3 synthetic_mvp.py --seed 123 --learners 50 \
  --output-dir data/synthetic --familiarity-scenario informative
```

Run Version 3:

```bash
python3 mastery_v3.py --data-dir data/synthetic
```

Run the complete test suite:

```bash
python3 -m unittest discover -v
```
