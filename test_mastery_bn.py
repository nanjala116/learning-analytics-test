import unittest

from mastery_bn import (
    action_options,
    ancestors,
    beta_binomial_log_marginal_likelihood,
    posterior_mastery,
    profile_concept_prior,
    recommend_retests_from_graph,
    sequential_mastery_posteriors,
)


class MasteryBayesianNetworkTests(unittest.TestCase):
    def test_beta_binomial_mastery_update_uses_conditional_beta_models(self):
        posterior = posterior_mastery(0.50, 8, 10)
        self.assertGreater(posterior, 0.50)
        self.assertLess(posterior, 1.0)
        self.assertAlmostEqual(posterior, 0.831306, places=5)

    def test_beta_binomial_likelihood_favors_high_score_under_mastery_prior(self):
        mastered = beta_binomial_log_marginal_likelihood(8, 10, 8, 2)
        not_mastered = beta_binomial_log_marginal_likelihood(8, 10, 9, 11)
        self.assertGreater(mastered, not_mastered)

    def test_profile_familiarity_prior_is_concept_specific(self):
        learner = {"education_stage": "undergraduate"}
        prior, source = profile_concept_prior(learner, {"addition": "confident", "division": "unfamiliar"}, "addition")
        self.assertAlmostEqual(prior, 0.84)
        self.assertEqual(source, "concept_familiarity+education_history")

    def test_familiarity_and_education_are_combined_when_both_apply(self):
        learner = {"education_stage": "primary"}
        prior, source = profile_concept_prior(learner, {"addition": "unfamiliar"}, "addition")
        self.assertEqual(prior, 0.40)
        self.assertEqual(source, "concept_familiarity+education_history")

    def test_education_prior_uses_generated_stage_labels(self):
        learner = {"education_stage": "primary"}
        prior, source = profile_concept_prior(learner, {"addition": "not_sure"}, "addition")
        self.assertEqual(prior, 0.65)
        self.assertEqual(source, "education_history")

    def test_prerequisite_prior_uses_prior_concept_estimates(self):
        rows = [
            {"learner_id": "L001", "assessment_block": "baseline", "concept": "addition", "correct": "1"},
            {"learner_id": "L001", "assessment_block": "baseline", "concept": "addition", "correct": "1"},
            {"learner_id": "L001", "assessment_block": "baseline", "concept": "addition", "correct": "1"},
            {"learner_id": "L001", "assessment_block": "baseline", "concept": "addition", "correct": "1"},
            {"learner_id": "L001", "assessment_block": "baseline", "concept": "subtraction", "correct": "1"},
            {"learner_id": "L001", "assessment_block": "baseline", "concept": "multiplication", "correct": "1"},
            {"learner_id": "L001", "assessment_block": "baseline", "concept": "multiplication", "correct": "0"},
        ]
        learners = [{"learner_id": "L001", "education_stage": "undergraduate"}]
        familiarity = [{"learner_id": "L001", "concept": "addition", "self_reported_familiarity": "not_sure"},
                       {"learner_id": "L001", "concept": "subtraction", "self_reported_familiarity": "not_sure"},
                       {"learner_id": "L001", "concept": "multiplication", "self_reported_familiarity": "not_sure"}]
        results = sequential_mastery_posteriors(rows, learners, familiarity)
        multiplication = [r for r in results if r["concept"] == "multiplication"][0]
        self.assertEqual(multiplication["prior_source"], "prerequisite_independence_approximation")

    def test_action_options_include_practice_for_mid_band_scores(self):
        band, actions = action_options(12, 20)
        self.assertEqual(band, "progressing")
        self.assertIn("practice", actions)
        self.assertIn("retake_test", actions)

    def test_ancestors_traverse_the_concept_graph(self):
        self.assertEqual(set(ancestors("division")), {"multiplication", "fractions", "decimals", "addition", "subtraction", "number_types", "place_value", "counting_and_number_sense"})

    def test_retest_recommendation_is_emitted_at_trigger_block(self):
        rows = [
            {"learner_id": "L001", "assessment_block": "formative_1", "concept": "multiplication", "posterior_mastery": 0.40},
            {"learner_id": "L001", "assessment_block": "formative_2", "concept": "division", "posterior_mastery": 0.85},
        ]
        recommendations = recommend_retests_from_graph(rows)
        self.assertEqual(len(recommendations), 1)
        self.assertEqual(recommendations[0]["trigger_block"], "formative_2")
        self.assertEqual(recommendations[0]["concept_to_retest"], "multiplication")

    def test_prerequisite_gap_adds_retest_action_to_weak_row(self):
        rows = [
            {"learner_id": "L001", "assessment_block": "formative_1", "concept": "multiplication", "correct": "0"},
            {"learner_id": "L001", "assessment_block": "formative_1", "concept": "multiplication", "correct": "0"},
            {"learner_id": "L001", "assessment_block": "formative_2", "concept": "division", "correct": "1"},
            {"learner_id": "L001", "assessment_block": "formative_2", "concept": "division", "correct": "1"},
            {"learner_id": "L001", "assessment_block": "formative_2", "concept": "division", "correct": "1"},
        ]
        learners = [{"learner_id": "L001", "education_stage": "undergraduate"}]
        familiarity = []
        results = sequential_mastery_posteriors(rows, learners, familiarity)
        multiplication = [r for r in results if r["concept"] == "multiplication"][0]
        self.assertTrue(multiplication["prerequisite_gap_flag"])
        self.assertIn("retake_test", multiplication["available_actions"])


if __name__ == "__main__":
    unittest.main()
