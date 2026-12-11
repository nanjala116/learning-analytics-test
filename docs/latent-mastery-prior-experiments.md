# Latent-mastery prior experiments

## What was tested

The notebook `notebooks/latent_mastery_prior_experiments.ipynb` tests the current model's starting mastery estimates and response assumptions. It compares neutral, familiarity-only, education-only and combined priors. It also varies familiarity mappings, tests informative, uninformative, misleading and permuted familiarity signals, and compares diffuse, default and concentrated response-rate assumptions.

The evaluation uses one fixed split from 50 simulated learners: 40 learners were outside the evaluation group, and 10 held-out learners were scored across 12 concepts each. That gives 120 learner-concept pairs. The same held-out learners are used for each comparison. Hidden simulator mastery labels are kept out of the estimates and used only for scoring.

## How to read the scores

- **Brier score** is the average squared difference between an estimated mastery probability and the hidden 0/1 mastery label. Zero is perfect; lower is better.
- **Log loss** penalizes confident wrong estimates more heavily. Lower is better.
- **Accuracy at 0.5** counts estimates of 0.5 or higher as mastered, then reports the share of labels classified correctly. Higher is better.

## Main results

On the default, informative-familiarity scenario, the combined prior had a Brier score of 0.1732 before baseline test scores and 0.1606 after those scores were included. Familiarity-only scored 0.1721 and 0.1647 at those stages. A neutral prior scored 0.2500 and 0.2231. The combined prior's after-test accuracy at the 0.5 cutoff was 0.7833.

The addition-only check isolates the education prior, which is configured only for addition. On this split, the addition-only Brier score for education-only was 0.3970 before the test and 0.2333 after it. The combined prior scored 0.2389 before and 0.1484 after. Familiarity-only scored 0.1902 before and 0.1787 after. These small-sample differences are diagnostic outputs, not a basis for choosing a real-learner prior.

When familiarity was made uninformative, misleading or permuted, the familiarity-only Brier score after the baseline test was 0.2503, 0.3296 and 0.2374, respectively. The informative condition scored 0.1647. This is a useful software check: the model responds to the quality of the rating signal. The generator intentionally makes informative familiarity depend on hidden baseline mastery, so its apparent advantage is partly built into the simulator.

Changing the response-rate Beta concentration while keeping the same means changed the combined-prior post-test Brier score from 0.1570 (diffuse) to 0.1606 (default) and 0.1636 (concentrated). The prior-only score remained 0.1732 because these settings affect the test-score update, not the starting estimate.

## Limits and how to rerun

These results use one synthetic split and assumptions shared by the generator and model. They prove nothing about real learners, valid prior values, learning gains or teaching outcomes. The education prior is available for addition only, so the education-only result across all concepts also includes neutral fallbacks. No real learner data were used.

Install the notebook packages with `pip install -r requirements-notebook.txt`, then run `jupyter lab` and open `notebooks/latent_mastery_prior_experiments.ipynb` from the repository root. The notebook reads the existing files under `data/synthetic/` and rewrites `data/synthetic/track_b_prior_ablation.csv`.
