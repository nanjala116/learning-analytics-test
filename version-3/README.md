# Archived Version 3 experiment

Version 3 was a comparison model that estimated the chance of answering a similar question correctly. It did not estimate the hidden mastered/not-mastered concept state used by the current Bayesian network.

The project now focuses on the concept-level latent-mastery model in the repository root. These files are retained as a record of the Version 3 experiment, not as part of the active workflow. The reports describe its assumptions and old synthetic results. Archived results should not be read as current results for the active model.

## Archived contents

- `mastery_v3.py` — Version 3 response-probability model.
- `compare_v3_track_b.py` — historical response-prediction comparison.
- `test_mastery_v3.py` and `test_compare_v3_track_b.py` — tests for that experiment.
- `notebooks/version_3_kappa_prior_experiments.ipynb` — prior and `kappa` exploration notebook.
- `docs/` — Version 3 design and comparison reports.
- `archive-data/synthetic/` — Version 3 outputs from the synthetic experiment.
- `requirements-notebook.txt` — notebook-only Python packages.

The archived Python files depend on shared generator and model files in the repository root. They are preserved for reference; the active test command does not include their tests.
