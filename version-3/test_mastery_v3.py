import unittest

from mastery_v3 import (
    ACTIVITY_LOGIT_EFFECT,
    KAPPA,
    beta_parameters,
    beta_update,
    actions,
    logistic,
    logit,
    prerequisite_mean,
    sequential_posteriors,
)


class MasteryV3Tests(unittest.TestCase):
    def test_score_actions_follow_agreed_bands_and_keep_all_choices_available(self):
        expected = [
            (8, 10, "mastered", "proceed"),
            (5, 10, "passed", "more_practice"),
            (3, 10, "weak", "view_summary"),
            (2, 10, "very_weak", "review_course"),
        ]
        choices = ["retake_test", "view_summary", "review_course"]
        for correct, total, band, recommendation in expected:
            with self.subTest(score=f"{correct}/{total}"):
                self.assertEqual(actions(correct, total), (band, recommendation, choices))

    def test_beta_update_is_standard_conjugacy(self):
        alpha, beta = beta_parameters(0.50)
        updated = beta_update(alpha, beta, 3, 4)
        self.assertEqual(updated, (alpha + 3, beta + 1))

    def test_beta_parameters_preserve_requested_mean_and_kappa(self):
        alpha, beta = beta_parameters(0.65, 10)
        self.assertAlmostEqual(alpha / (alpha + beta), 0.65)
        self.assertAlmostEqual(alpha + beta, 10.0)

    def test_prerequisite_mean_uses_direct_parent_means(self):
        mean, source = prerequisite_mean("multiplication", 0.70, {"addition": 0.80, "subtraction": 0.40})
        expected = 0.65 * 0.70 + 0.35 * 0.60
        self.assertAlmostEqual(mean, expected)
        self.assertEqual(source, "profile+direct_prerequisites")

    def test_activity_increases_next_prior_mean(self):
        from mastery_v3 import activity_adjusted_prior
        alpha, beta = beta_parameters(0.50)
        updated_alpha, updated_beta, source = activity_adjusted_prior(alpha, beta, True)
        self.assertGreater(updated_alpha / (updated_alpha + updated_beta), 0.50)
        self.assertEqual(source, "previous_posterior+review_activity")
        self.assertAlmostEqual(logistic(logit(0.50) + ACTIVITY_LOGIT_EFFECT), updated_alpha / KAPPA)

    def test_sequential_output_contains_one_simple_beta_posterior(self):
        rows = [
            {"learner_id": "L001", "assessment_block": "baseline", "concept": "addition", "correct": "1", "resource_activity": "0"},
            {"learner_id": "L001", "assessment_block": "baseline", "concept": "addition", "correct": "1", "resource_activity": "0"},
            {"learner_id": "L001", "assessment_block": "baseline", "concept": "addition", "correct": "1", "resource_activity": "0"},
            {"learner_id": "L001", "assessment_block": "baseline", "concept": "addition", "correct": "0", "resource_activity": "0"},
            {"learner_id": "L001", "assessment_block": "formative_1", "concept": "addition", "correct": "1", "resource_activity": "1"},
            {"learner_id": "L001", "assessment_block": "formative_1", "concept": "addition", "correct": "1", "resource_activity": "1"},
        ]
        learners = [{"learner_id": "L001", "education_stage": "undergraduate", "prior_math_exposure": "ordinary"}]
        familiarity = [{"learner_id": "L001", "concept": "addition", "self_reported_familiarity": "not_sure"}]
        result = sequential_posteriors(rows, learners, familiarity)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["posterior_alpha"], result[0]["prior_alpha"] + 3)
        self.assertEqual(result[1]["prior_source"], "previous_posterior+review_activity")

    def test_posterior_carries_forward_across_a_block_without_that_concept(self):
        rows = [
            {"learner_id": "L001", "assessment_block": "baseline", "concept": "counting_and_number_sense", "correct": "1", "resource_activity": "0"},
            {"learner_id": "L001", "assessment_block": "formative_1", "concept": "addition", "correct": "1", "resource_activity": "0"},
            {"learner_id": "L001", "assessment_block": "formative_2", "concept": "counting_and_number_sense", "correct": "1", "resource_activity": "0"},
        ]
        learners = [{"learner_id": "L001", "education_stage": "primary", "prior_math_exposure": "ordinary"}]
        results = sequential_posteriors(rows, learners, [])
        counting_rows = [row for row in results if row["concept"] == "counting_and_number_sense"]

        self.assertEqual(len(counting_rows), 2)
        self.assertAlmostEqual(counting_rows[1]["prior_mean"], counting_rows[0]["posterior_mean"])
        self.assertEqual(counting_rows[1]["prior_source"], "previous_posterior")


if __name__ == "__main__":
    unittest.main()
