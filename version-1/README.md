# Version 1 archive

This directory preserves the earlier Prolog and exploratory work so it remains available for reference without crowding or confusing the active Version 2 Bayesian-network workspace at the repository root.

## Archived contents

- `prolog/` — the earlier path-generation, simulation and mastery estimator implementation. In particular, `estimate_mastery.pl` uses the fractional evidence weight `λ = 0.25` discussed in the prior prototype.
- `docs/pre-coding-report.md` — earlier design notes.
- `notebooks/bayesian_network_explainability.ipynb` — exploratory analysis notebook.
- `results/` — the earlier λ-based posterior explanation, generated posterior examples, their generator, and the historical test record.
- `data/` — earlier Prolog demo data and subtopic/overall-score tables that are not inputs to the active Python BN.

The archive is retained for reproducibility and history, not as the current model specification. Version 2's active inference, priors, data flow and test instructions are described in the root [`README.md`](../README.md) and [`docs/current-bayesian-network.md`](../docs/current-bayesian-network.md). The current Python project does not require SWI-Prolog.
