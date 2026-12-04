import unittest
from pathlib import Path

from track_b_prior_experiments import evaluate


class PriorExperimentTests(unittest.TestCase):
    def test_experiment_contains_ablation_and_sensitivity_variants(self):
        results = evaluate(Path("data/synthetic"), seed=123, test_fraction=0.20)
        variants = {(row["variant"], row["sensitivity_mapping"]) for row in results}
        self.assertTrue({
            ("neutral", "default"),
            ("familiarity", "default"),
            ("education", "default"),
            ("combined", "default"),
            ("familiarity", "compressed"),
            ("familiarity", "expanded"),
        }.issubset(variants))

    def test_experiment_is_learner_held_out_and_has_prior_and_posterior_metrics(self):
        results = evaluate(Path("data/synthetic"), seed=123, test_fraction=0.20)
        self.assertTrue(all(row["split"] == "learner_held_out_test" for row in results))
        stages = {row["stage"] for row in results}
        self.assertIn("prior_only", stages)
        self.assertIn("posterior_after_baseline", stages)
        self.assertIn("response_rate_check", stages)


if __name__ == "__main__":
    unittest.main()
