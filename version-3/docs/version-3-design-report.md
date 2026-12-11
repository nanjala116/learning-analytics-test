# Version 3: a simpler response-probability model

## What this model estimates

Version 3 estimates the chance that a learner will answer a similar question correctly for each concept. It keeps one response probability per learner and concept. It does not contain a separate mastered/not-mastered state.

The current Bayesian network has a different goal: it treats concept mastery as hidden and uses test results and other evidence to estimate whether the learner has mastered the concept. Version 3 is included as a simpler comparison. Its response probability should not be called a probability of mastery.

The prerequisite graph informs Version 3's starting estimate for a concept. Version 3 is not a joint Bayesian network. It does not yet infer one overall course-mastery result.

## How the Beta update works

The model starts with a Beta distribution. Its two parameters are called alpha and beta. The starting mean is alpha divided by alpha plus beta. The setting `kappa` is the sum of alpha and beta, so it controls how strongly the starting mean counts.

For example, if the starting mean is 0.60 and `kappa` is 10, the starting parameters are alpha 6 and beta 4. If the learner then gets 7 of 10 questions right, the updated parameters are alpha 13 and beta 7. The updated mean is 13 divided by 20, or 0.65.

The model treats all questions for one learner, concept and block as comparable questions with the same chance of a correct answer. The generator varies question difficulty, so this is a simplifying assumption. A later experiment can compare difficulty groups or item-level models.

## Prior information

The starting mean can use familiarity, education, prior mathematics exposure and prerequisite estimates. Familiarity and education are averaged when both are available. Education priors currently exist for addition only. Direct prerequisites are combined with the learner-profile mean using the documented 0.35 blend weight.

The default `kappa` is 10. The familiarity values, education values, background adjustments and prerequisite weight are provisional choices. They have not been calibrated on real learner data.

## Evidence across assessment blocks

The model carries a learner's latest concept estimate forward when that concept is not tested in an intervening block. When the concept is tested again, the new score updates the carried estimate.

A recorded resource activity shifts the next prior mean upward on a log-odds scale and resets its strength to `kappa=10`. This is a testable modeling choice. The synthetic data cannot show that the activity caused a learning gain.

Assessment blocks are ordered, but the model has no calendar-time input and no forgetting or decay rule. Time-based change remains future work.

## Score bands and choices

Version 3 uses the same current-score policy as the main model:

| Current score | Band | Leading recommendation |
|---|---|---|
| 80% or higher | `mastered` | Proceed |
| 50% to below 80% | `passed` | More practice |
| 30% to below 50% | `weak` | View a summary first; full review is optional |
| Below 30% | `very_weak` | Review the course first |

Learners can choose any combination of retaking the test, viewing a summary and reviewing the course. The score recommendation does not restrict those choices. These score bands guide actions; they do not make Version 3 a latent-mastery model.

## From concept to course mastery

Version 3 produces one response-probability estimate per concept. It does not combine these estimates into an overall course-mastery decision. The current Bayesian network also has no finalized course-level rule. A future rule needs to identify required concepts, account for prerequisites and set the evidence threshold for the course standard.

## Comparison results

`compare_v3_track_b.py` predicts question responses on 10 held-out learners. Each assessment block is predicted before its answers update the model. The other 40 learners are not used to fit model settings. Resource activity is disabled so the comparison focuses on the models' starting estimates and score updates.

A Brier score is the average squared difference between each predicted probability and the observed answer, coded as 0 or 1. Zero is perfect and lower is better. Log loss also scores probability predictions and gives a larger penalty to confident mistakes. Lower is better. Accuracy at 0.5 is the proportion of answers classified correctly when probabilities of at least 0.5 count as a prediction of correct.

The saved comparison covers 1,900 question responses. Version 3 has a Brier score of 0.2496, log loss of 0.6951 and accuracy of 0.5647. The current network has a Brier score of 0.2302, log loss of 0.6518 and accuracy of 0.5932. The notebook tests other Version 3 prior and `kappa` settings. Its best Brier and log-loss setting is the education encoding with `kappa=10`, with scores of 0.2339 and 0.6602.

These are results from one synthetic cohort and one held-out split. They prove nothing about real learners, concept mastery or teaching outcomes. The generator and models share assumptions, and those assumptions can shape the results.

## Run the model and tests

From the repository root:

```bash
python3 mastery_v3.py --data-dir data/synthetic
python3 compare_v3_track_b.py --data-dir data/synthetic --seed 123 --test-fraction 0.20
python3 -m unittest discover -v
```
