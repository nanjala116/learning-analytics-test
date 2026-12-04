import unittest
from pathlib import Path

from track_b_prior_experiments import SENSITIVITY_MAPS, evaluate, prior_for_mode


class PriorExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = evaluate(Path("data/synthetic"), seed=123, test_fraction=0.20)

    def test_combined_experiment_prior_averages_available_profile_sources(self):
        prior = prior_for_mode(
            "combined", {"education_stage": "primary"}, {"addition": "unfamiliar"},
            "addition", {}, SENSITIVITY_MAPS["default"],
        )
        self.assertAlmostEqual(prior, 0.40)

    def test_experiment_contains_prior_ablation_and_mapping_sensitivity_variants(self):
        variants = {(row["variant"], row["sensitivity_mapping"]) for row in self.results}
        self.assertTrue({
            ("neutral", "default"),
            ("familiarity", "default"),
            ("education", "default"),
            ("combined", "default"),
            ("familiarity", "compressed"),
            ("familiarity", "expanded"),
        }.issubset(variants))

    def test_experiment_includes_all_familiarity_sanity_scenarios(self):
        scenarios = {row["familiarity_scenario"] for row in self.results}
        self.assertEqual(scenarios, {"informative", "uninformative", "misleading", "permuted"})

    def test_response_beta_sensitivity_preserves_prior_stage_and_varies_posterior(self):
        selected = [row for row in self.results if row["familiarity_scenario"] == "informative"
                    and row["variant"] == "combined" and row["sensitivity_mapping"] == "default"]
        names = {row["response_beta_sensitivity"] for row in selected}
        self.assertEqual(names, {"default", "diffuse_same_means", "concentrated_same_means"})
        prior = {row["response_beta_sensitivity"]: row["value"] for row in selected
                 if row["stage"] == "prior_only" and row["metric"] == "brier"}
        self.assertAlmostEqual(prior["default"], prior["diffuse_same_means"])
        self.assertAlmostEqual(prior["default"], prior["concentrated_same_means"])
        posterior = {row["response_beta_sensitivity"]: row["value"] for row in selected
                     if row["stage"] == "posterior_after_baseline" and row["metric"] == "brier"}
        self.assertEqual(len(set(posterior.values())), 3)

    def test_experiment_is_learner_held_out_and_has_prior_and_posterior_metrics(self):
        self.assertTrue(all(row["split"] == "learner_held_out_test" for row in self.results))
        stages = {row["stage"] for row in self.results}
        self.assertIn("prior_only", stages)
        self.assertIn("posterior_after_baseline", stages)
        self.assertIn("response_rate_check", stages)


if __name__ == "__main__":
    unittest.main()
