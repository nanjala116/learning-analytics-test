# Current Bayesian network

## Purpose

`mastery_bn.py` is the current concept-level latent-mastery model. Mastery is not directly observed. For each learner and concept, the model estimates whether the learner has mastered it from assessment results and other evidence.

This follows the general idea behind school assessments: observed work is evidence used to judge achievement. A test score is evidence about mastery; it is not the mastery state itself. The action policy uses the score directly, while the Bayesian update estimates the hidden state and its uncertainty.

`bayesian_mvp.py` is only a response-rate comparison. Version 3 is archived under `version-3/`; it estimated the chance of a correct answer rather than the hidden mastery state used by the current model.

## How a score changes the estimate

The network considers two possible learner states for each concept: mastered and not mastered. Each state has an assumed distribution for the number of correct answers:

| Learner state | Response-rate prior | Average correct-response rate |
|---|---:|---:|
| Mastered | `Beta(8, 2)` | 0.80 |
| Not mastered | `Beta(9, 11)` | 0.45 |

The Beta distributions allow uncertainty around each average. The model calculates how likely the observed score would be under each state, then updates the chance of mastery. These settings are assumptions for the synthetic MVP. They are not measured from real learners.

## Where the starting estimate comes from

The model selects the first available source in this order:

1. If familiarity and education priors are both set for the concept, it averages them equally.
2. If only one is set, it uses that one.
3. If neither is set, it uses available prerequisite estimates.
4. If a root concept has no prerequisite evidence, it starts at 0.50.

Familiarity maps to these provisional starting values: `unfamiliar` 0.15, `vaguely_familiar` 0.35, `familiar` 0.60, and `confident` 0.80. `not_sure` does not supply a familiarity prior.

Education priors are currently set for addition only: primary 0.65, lower secondary 0.75, upper secondary 0.82, undergraduate 0.88, postgraduate 0.90, and adult continuing education 0.78. These are assumptions, not validated values.

When all direct prerequisite estimates are available, the network combines them to form a prior for the next concept. If required prerequisite evidence is missing, it uses 0.50 instead. See `mastery_bn.py` for the settings used in this fallback.

## Assessment attempts and actions

Each assessment attempt has its own score and denominator. A retest does not add its questions to the previous attempt. Earlier attempts remain in the history. The latest concept estimate carries forward to the next assessment block.

The recommendation comes from the current attempt's score:

| Score | Band | Leading recommendation |
|---|---|---|
| 80% or higher | `mastered` | Proceed |
| 50% to below 80% | `passed` | More practice |
| 30% to below 50% | `weak` | View a summary first; full review is optional |
| Below 30% | `very_weak` | Review the course first |

All learners can choose any combination of `retake_test`, `view_summary` and `review_course`. The recommendation guides the learner; it does not block an option. A score band is an action rule, not a declaration that the hidden mastery state is certain.

If a learner does well on an advanced concept while the latest evidence for a prerequisite is weak, the network flags that prerequisite for a retest. Each learner/prerequisite pair is flagged at most once. This adds an action recommendation; it does not change the stored score or mastery estimate.

## From concept mastery to course mastery

The current implementation estimates mastery one concept at a time. It does not yet combine those estimates into one course-level mastery result or define a certificate threshold.

A later course-level rule needs to state which concepts are required, how prerequisite relationships affect the decision, and what evidence is enough to say the learner has met the course standard. School certificates are a useful analogy for evidence-based decisions, but the rule must be specified and tested for this course.

## What the experiments test

`track_b_prior_experiments.py` compares prior choices, familiarity-signal scenarios and alternative strengths for the response assumptions. The generator keeps hidden mastery labels separate from model inputs. Those labels are used only to score results after inference.

All results use simulated learners and answers created from stated assumptions. They prove nothing about real learner mastery or teaching outcomes. Tests check that the code follows selected rules; they do not validate the rules with real data.

## Time and forgetting

The model processes assessment blocks in order. It does not use calendar dates, elapsed time or a forgetting curve. Time-based change remains future work.
