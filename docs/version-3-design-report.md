# Version 3 design report: a simpler prerequisite-aware Bayesian tutor

## Recommendation

Version 3 should use one continuous latent concept-mastery parameter per learner and concept. The parameter represents the learner's probability of answering a representative question correctly. Its uncertainty is represented with one Beta distribution.

The model should remove the separate mastery state and the separate pair of conditional response-rate distributions from the core MVP. Those components make the model harder to explain without adding enough value for the current project stage.

Prerequisites should influence the **mean of the child's Beta prior**. The assessment score should then update that Beta distribution with the ordinary Beta-Binomial conjugate update. This gives the project one clear probabilistic path:

```text
learner background, familiarity, prerequisites, resource activity
                              |
                              v
                    prior mean for concept c
                              |
                              v
          theta(i,c) ~ Beta(alpha(i,c), beta(i,c))
                              |
                              v
             score X(i,c) ~ Binomial(n(i,c), theta(i,c))
                              |
                              v
                    posterior concept estimate
```

## Why the current architecture is difficult to explain

The current Track B model contains several probabilistic layers:

1. A prior probability for latent mastery.
2. A latent mastered/not-mastered state.
3. A Beta distribution for response rates conditional on mastery.
4. A second Beta distribution for response rates conditional on non-mastery.
5. A Beta-Binomial marginal likelihood for the score.
6. Profile and prerequisite rules that determine the initial mastery probability.

Each layer is defensible in isolation. Together they make it difficult to explain what a node means and which prior is being updated. A supervisor or reader can reasonably ask whether the model is estimating mastery, response accuracy, or both.

Version 3 should use one latent continuous parameter. The parameter has a direct interpretation, and the Beta prior remains the standard distribution for an unknown probability.

## The proposed model

For learner `i` and concept `c`, define:

\[
\theta_{i,c}\in[0,1]
\]

where `theta` is the learner's current probability of answering a representative question for concept `c` correctly.

The prior is:

\[
\theta_{i,c}\sim\operatorname{Beta}(\alpha_{i,c},\beta_{i,c})
\]

The prior mean is:

\[
\mu_{i,c}=E[\theta_{i,c}]
=\frac{\alpha_{i,c}}{\alpha_{i,c}+\beta_{i,c}}
\]

A concentration value `kappa` controls how strongly the prior is held:

\[
\alpha_{i,c}=\kappa\mu_{i,c}
\]

\[
\beta_{i,c}=\kappa(1-\mu_{i,c})
\]

The assessment score is:

\[
X_{i,c,t}\mid\theta_{i,c,t}
\sim\operatorname{Binomial}(n_{i,c,t},\theta_{i,c,t})
\]

If the learner answers `x` of `n` questions correctly, the posterior is:

\[
\theta_{i,c}\mid X=x
\sim
\operatorname{Beta}(\alpha_{i,c}+x,\beta_{i,c}+n-x)
\]

The posterior mean is:

\[
E[\theta_{i,c}\mid X=x]
=
\frac{\alpha_{i,c}+x}{\alpha_{i,c}+\beta_{i,c}+n}
\]

This is the same standard Beta-Binomial update used in the existing response-probability baseline. Version 3 changes how the prior parameters are selected so that learner background and prerequisites enter through the prior mean.

## How learner information determines the prior mean

The prior mean should be calculated on the logit scale. This keeps the result inside `[0,1]` after applying the logistic function:

\[
\operatorname{logit}(\mu_{i,c})
=
 b_c
 +w_B B_i
 +w_F F_{i,c}
 +w_R R_{i,c}
 +w_P P_{i,c}
\]

where:

- `b_c` is the concept intercept;
- `B_i` represents learner background;
- `F_{i,c}` is concept familiarity;
- `R_{i,c}` records watched or reviewed learning material;
- `P_{i,c}` is the prerequisite contribution;
- the `w` terms are transparent weights.

The prior mean is then:

\[
\mu_{i,c}=\operatorname{logistic}(\operatorname{logit}(\mu_{i,c}))
\]

The project does not need to estimate these weights in the first MVP. It can use documented values and later compare them through sensitivity experiments.

## The simplest disciplined prerequisite calculation

For a foundational concept with no parents, set:

\[
P_{i,c}=0
\]

For a concept with prerequisites, use the posterior means of its direct prerequisite concepts:

\[
P_{i,c}
=
\sum_{p\in Parents(c)}\lambda_{c,p}\,m_{i,p}
\]

where:

- `m(i,p)` is the latest posterior mean for prerequisite `p`;
- `lambda(c,p)` is the weight for that prerequisite;
- the weights sum to one.

For equal weighting:

\[
\lambda_{c,p}=\frac{1}{|Parents(c)|}
\]

For a single prerequisite:

\[
P_{i,c}=m_{i,p}
\]

This calculation is easy to inspect. If multiplication depends on addition and subtraction, its prerequisite contribution can be:

\[
P_{i,\text{multiplication}}
=
0.5m_{i,\text{addition}}
+0.5m_{i,\text{subtraction}}
\]

A weak prerequisite lowers the child's prior mean. It does not force the child posterior to zero. A strong assessment on the child can still raise its posterior through ordinary Beta updating.

The first implementation should use direct parents only. Ancestors can still be used for diagnostic messages and retest recommendations. Passing all ancestors into the prior calculation would count the same information through several paths and make the model harder to explain.

## How observable activities should enter

Watched videos and reviewed resources are observed boolean variables. They should affect the next prior mean or the transition into the next block.

For example:

\[
R_{i,c,t}\in\{0,1\}
\]

can contribute:

\[
+w_RR_{i,c,t}
\]

on the logit scale. A reviewed resource therefore raises the next prior mean by a documented amount. It does not change the historical assessment score.

The same approach works for a watched video, completed practice activity, or reviewed summary. Each activity should have a single documented effect in the MVP. The model should not create a separate probability distribution for each activity.

## Selecting the concentration parameter

The concentration is the effective prior strength:

\[
\kappa=\alpha+\beta
\]

A small value allows a short assessment to move the posterior quickly. A large value makes the profile and prerequisite information more influential.

A practical MVP sensitivity grid is:

| Concentration | Interpretation |
|---:|---|
| 2 | Very weak prior; assessment dominates quickly |
| 5 | Weak prior; useful for short formative tests |
| 10 | Moderate prior; reasonable starting value |
| 20 | Strong prior; profile information persists longer |

The project should begin with one documented value, such as `kappa=5` or `kappa=10`, and compare the grid in a sensitivity experiment. The value is a modeling assumption until real learner data can calibrate it.

## Evidence blocks and posterior carry-forward

The MVP treats time as assessment blocks rather than calendar time. The baseline is block `t=0`. Formative assessments, resource activity, retests, and the final assessment are later blocks.

For a concept with no intervention transition, carry the posterior parameters forward:

\[
\alpha_{t+1}^{prior}=\alpha_t^{posterior}
\]

\[
\beta_{t+1}^{prior}=\beta_t^{posterior}
\]

After a resource activity, the model can construct a new prior mean from the previous posterior mean and the activity indicator. It should then choose a new concentration and form the next Beta prior. This separates learning activity from test evidence.

A retest is a new evidence block. It should add new evidence to the concept history. It should not overwrite the earlier attempt.

## Readiness and action policy

Exam readiness can be derived from the posterior mean and posterior uncertainty.

A simple first policy is:

- high posterior mean with a narrow interval: continue or take an extension;
- high posterior mean with a wide interval: practise or retest;
- low posterior mean: review the concept or its prerequisites;
- a strong advanced concept with a weak earlier prerequisite: recommend a prerequisite review or retest.

The policy should read the posterior output. It should not create another mastery variable. The score band can remain as a separate learner-facing action rule, while the Beta posterior provides the probabilistic estimate.

## What Version 3 removes

Version 3 should remove these components from the primary model:

- the separate Bernoulli mastery state `K`;
- separate `Beta(8,2)` and `Beta(9,11)` response-rate models conditional on `K`;
- the latent-state Beta-binomial marginal-likelihood calculation;
- a second mastery probability that competes with the continuous Beta parameter.

The existing Track A and Track B implementations can remain in the repository as historical comparison models. A new `mastery_v3.py` should be clearly labelled as the recommended simplified architecture.

## Evaluation plan

The synthetic evaluation should test whether the model behaves as designed under controlled conditions.

### Prior sensitivity

Compare several values of `kappa` while keeping the prior mean construction fixed. Report Brier score, log loss, calibration, and posterior movement after baseline and formative assessments.

### Prerequisite sensitivity

Compare equal parent weights with alternative documented weights. For example, compare equal weights with a configuration that gives the most foundational parent twice the weight of the other parent.

### Activity effect

Compare learners with and without a recorded review activity before the next assessment. Check whether the prior mean moves by the configured amount and whether assessment evidence still updates the posterior normally.

### Controlled familiarity scenarios

Use three rating-generation conditions:

1. informative familiarity ratings;
2. uninformative ratings with the same rating distribution across mastery levels;
3. misleading ratings with the relationship reversed.

Permuting ratings across learners is a negative control. The informative condition should outperform the neutral prior. The uninformative condition should be close to neutral. The misleading condition should perform worse.

### Learner-level data splits

Use learner-level held-out splits. Questions from one learner must not appear in both tuning and evaluation. The current synthetic data remains a pipeline test until real learners have an independent mastery criterion.

## Recommended implementation sequence

1. Add `mastery_v3.py` beside the existing Track A and Track B files.
2. Implement the Beta prior parameterization with `mu` and `kappa`.
3. Implement direct-parent prerequisite means with configurable weights.
4. Carry posterior `alpha` and `beta` values across evidence blocks.
5. Add boolean activity effects to the next prior mean.
6. Add tests for conjugacy, prerequisite influence, activity influence, and posterior carry-forward.
7. Add a Version 3 experiment module for concentration and prerequisite-weight sensitivity.
8. Update the notebook so Track A, Track B, and Version 3 are compared without presenting them as the same model.

## Final design decision

The simplest disciplined way to include prerequisite knowledge is:

> Use the prerequisite posterior means to set the mean of the child concept's Beta prior. Use the observed score to update that Beta distribution with the standard Beta-Binomial rule.

This gives each concept one probability distribution, one prior construction, one evidence update, and one interpretable posterior estimate.
