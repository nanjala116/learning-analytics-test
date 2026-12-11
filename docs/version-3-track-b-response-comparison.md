# Version 3 versus Track B response-prediction comparison

This experiment uses the same synthetic assessment responses and a learner-level holdout. Each assessment block is predicted before its answers update the model. Resource activity is disabled for both models.

## Protocol

- Learners in training split: 40
- Learners in held-out split: 10
- Beta prior concentration for Version 3: kappa = 10.0
- Prediction unit: individual assessment question
- Resource activity used: no

## Held-out response metrics

| Model | Questions | Brier score | Log loss | Accuracy at 0.5 |
|---|---:|---:|---:|---:|
| Version 3 | 1900 | 0.249637 | 0.695114 | 0.564737 |
| Track B | 1900 | 0.230204 | 0.651764 | 0.593158 |

## Interpretation

Lower Brier score and lower log loss are better. Higher accuracy is better. These are synthetic diagnostics for the declared split and assumptions. They do not establish real-world mastery accuracy.
