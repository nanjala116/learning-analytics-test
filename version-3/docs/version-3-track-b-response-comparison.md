# Version 3 versus Track B response-prediction comparison

This experiment uses the same synthetic assessment responses and a learner-level holdout. Each assessment block is predicted before its answers update the model. Resource activity is disabled for both models.

## Protocol

- Other learners not used in this evaluation: 40
- Learners in held-out split: 10
- Model settings fitted on the other learners: no
- Beta prior concentration for Version 3: kappa = 10.0
- Prediction unit: individual assessment question
- Resource activity used: no

## Held-out response metrics

| Model | Questions | Brier score | Log loss | Accuracy at 0.5 |
|---|---:|---:|---:|---:|
| Version 3 | 1900 | 0.249637 | 0.695114 | 0.564737 |
| Track B | 1900 | 0.230204 | 0.651764 | 0.593158 |

## How to read the scores

A Brier score is the average squared difference between a predicted probability and the observed answer (0 or 1). Zero is perfect; lower is better. Log loss also scores probabilities and penalizes confident wrong predictions more; lower is better. Accuracy at 0.5 is the share of answers classified correctly when probabilities of at least 0.5 count as a prediction of correct. These metrics score question responses, not mastery estimates.

## Limits

This is one evaluation split from generated learner data. The generator and models share assumptions. The results prove nothing about real learners, mastery or teaching outcomes.
