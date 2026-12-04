import unittest

from mastery_bn import (
    action_options,
    ancestors,
    beta_binomial_log_marginal_likelihood,
    posterior_mastery,
    profile_concept_prior,
    recommend_retests_from_graph,
    recommended_next_step,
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

    def test_response_beta_concentration_changes_posterior(self):
        default = posterior_mastery(0.5, 8, 10)
        diffuse = posterior_mastery(0.5, 8, 10, (4, 1), (4.5, 5.5))
        concentrated = posterior_mastery(0.5, 8, 10, (16, 4), (18, 22))
        self.assertNotAlmostEqual(default, diffuse)
        self.assertNotAlmostEqual(default, concentrated)

    def test_profile_familiarity_prior_is_concept_specific(self):
        learner = {"education_stage": "undergraduate"}
        prior, source = profile_concept_prior(learner, {"addition": "confident", "division": "unfamiliar"}, "addition")
        self.assertAlmostEqual(prior, 0.84)
        self.assertEqual(source, "equal_weight_familiarity_education")

    def test_familiarity_and_education_are_equal_weighted_when_both_exist(self):
        learner = {"education_stage": "primary"}
        prior, source = profile_concept_prior(learner, {"addition": "unfamiliar"}, "addition")
        self.assertEqual(prior, 0.40)
        self.assertEqual(source, "equal_weight_familiarity_education")

    def test_education_prior_is_used_when_familiarity_is_not_sure(self):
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
        familiarity = [
            {"learner_id": "L001", "concept": "addition", "self_reported_familiarity": "not_sure"},
            {"learner_id": "L001", "concept": "subtraction", "self_reported_familiarity": "not_sure"},
            {"learner_id": "L001", "concept": "multiplication", "self_reported_familiarity": "not_sure"},
        ]
        results = sequential_mastery_posteriors(rows, learners, familiarity)
        multiplication = [r for r in results if r["concept"] == "multiplication"][0]
        self.assertEqual(multiplication["prior_source"], "prerequisite_independence_approximation")

    def test_passed_band_recommends_practice_without_restricting_learner_choices(self):
        band, actions = action_options(12, 20)
        self.assertEqual(band, "passed")
        self.assertEqual(recommended_next_step(12, 20), "more_practice")
        self.assertEqual(set(actions), {"retake_test", "view_summary", "review_course"})

    def test_exact_action_policy_boundaries(self):
        self.assertEqual(action_options(16, 20)[0], "mastered")
        self.assertEqual(action_options(10, 20)[0], "passed")
        self.assertEqual(action_options(9, 20)[0], "weak")
        self.assertEqual(action_options(6, 20)[0], "weak")
        self.assertEqual(action_options(5, 20)[0], "very_weak")
        self.assertEqual(recommended_next_step(16, 20), "proceed")
        self.assertEqual(recommended_next_step(10, 20), "more_practice")
        self.assertEqual(recommended_next_step(9, 20), "view_summary")
        self.assertEqual(recommended_next_step(5, 20), "review_course")
        for score in (16, 10, 9, 5):
            self.assertEqual(set(action_options(score, 20)[1]), {"retake_test", "view_summary", "review_course"})

    def test_ancestors_traverse_the_concept_graph(self):
        self.assertEqual(set(ancestors("division")), {"multiplication", "fractions", "decimals", "addition", "subtraction", "number_types", "place_value", "counting_and_number_sense"})

    def test_retest_recommendation_is_emitted_at_trigger_block(self):
        rows = [
            {"learner_id": "L001", "assessment_block": "formative_2", "concept": "multiplication", "posterior_mastery": 0.40},
            {"learner_id": "L001", "assessment_block": "formative_2", "concept": "division", "posterior_mastery": 0.85},
        ]
        recommendations = recommend_retests_from_graph(rows)
        self.assertEqual(len(recommendations), 1)
        self.assertEqual(recommendations[0]["trigger_block"], "formative_2")
        self.assertEqual(recommendations[0]["concept_to_retest"], "multiplication")

    def test_advanced_result_uses_latest_earlier_prerequisite_evidence_once(self):
        rows = [
            {"learner_id": "L001", "assessment_block": "baseline", "concept": "multiplication", "posterior_mastery": 0.30},
            {"learner_id": "L001", "assessment_block": "formative_2", "concept": "division", "posterior_mastery": 0.88},
            {"learner_id": "L001", "assessment_block": "formative_3", "concept": "division", "posterior_mastery": 0.91},
        ]
        recommendations = recommend_retests_from_graph(rows)
        multiplication = [row for row in recommendations if row["concept_to_retest"] == "multiplication"]
        self.assertEqual(len(multiplication), 1)
        self.assertEqual(multiplication[0]["trigger_block"], "formative_2")
        self.assertEqual(multiplication[0]["weak_evidence_block"], "baseline")

    def test_cross_block_action_flag_is_added_only_to_the_latest_weak_row(self):
        rows = [
            {"learner_id": "L001", "assessment_block": "baseline", "concept": "multiplication", "correct": "0"}
            for _ in range(5)
        ]
        rows += [
            {"learner_id": "L001", "assessment_block": block, "concept": "division", "correct": "1"}
            for block in ("formative_2", "formative_3") for _ in range(5)
        ]
        posteriors = sequential_mastery_posteriors(
            rows, [{"learner_id": "L001", "education_stage": "undergraduate"}], []
        )
        flagged = [row for row in posteriors if row["concept"] == "multiplication" and row["prerequisite_gap_flag"]]
        recommendations = recommend_retests_from_graph(posteriors)
        self.assertEqual(len(flagged), 1)
        self.assertEqual(flagged[0]["assessment_block"], "baseline")
        self.assertEqual(flagged[0]["prerequisite_gap_trigger_block"], "formative_2")
        self.assertEqual(len([row for row in recommendations if row["concept_to_retest"] == "multiplication"]), 1)

    def test_prerequisite_gap_adds_retest_action_to_weak_row(self):
        rows = [
            {"learner_id": "L001", "assessment_block": "formative_2", "concept": "multiplication", "correct": "0"},
            {"learner_id": "L001", "assessment_block": "formative_2", "concept": "multiplication", "correct": "0"},
            {"learner_id": "L001", "assessment_block": "formative_2", "concept": "division", "correct": "1"},
            {"learner_id": "L001", "assessment_block": "formative_2", "concept": "division", "correct": "1"},
            {"learner_id": "L001", "assessment_block": "formative_2", "concept": "division", "correct": "1"},
        ]
        learners = [{"learner_id": "L001", "education_stage": "undergraduate"}]
        results = sequential_mastery_posteriors(rows, learners, [])
        multiplication = [r for r in results if r["concept"] == "multiplication"][0]
        self.assertTrue(multiplication["prerequisite_gap_flag"])
        self.assertEqual(multiplication["prerequisite_gap_trigger_block"], "formative_2")
        self.assertIn("retake_test", multiplication["available_actions"])


if __name__ == "__main__":
    unittest.main()
