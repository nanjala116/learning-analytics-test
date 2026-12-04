import csv
import unittest
from collections import Counter

from bayesian_mvp import posterior_mean, recommend_retests, sequential_posteriors
from synthetic_mvp import BASELINE_BLUEPRINT, generate, score_band


class SyntheticMvpTests(unittest.TestCase):
    def test_generates_exactly_fifty_profiled_learners_without_archetypes(self):
        learners, familiarity, observations, truth = generate(50, 123)
        self.assertEqual(len(learners), 50)
        self.assertTrue(all("archetype" not in learner for learner in learners))
        self.assertEqual(len(familiarity), 50 * 12)
        self.assertTrue(observations)
        self.assertTrue(truth)

    def test_familiarity_signal_scenarios_are_noisy_and_directionally_controlled(self):
        rating_value = {"unfamiliar": 0, "vaguely_familiar": 1, "not_sure": 1.5, "familiar": 2, "confident": 3}
        correlations = {}
        for scenario in ("informative", "uninformative", "misleading", "permuted"):
            _, familiarity, _, truth = generate(50, 123, scenario)
            truth_by_key = {
                (row["learner_id"], row["assessment_block"]): set(row["hidden_mastery_concepts"].split(";"))
                for row in truth if row["assessment_block"] == "baseline"
            }
            values = []
            for row in familiarity:
                mastered = int(row["concept"] in truth_by_key[(row["learner_id"], "baseline")])
                values.append((rating_value[row["self_reported_familiarity"]], mastered))
            mean_x = sum(x for x, _ in values) / len(values)
            mean_y = sum(y for _, y in values) / len(values)
            covariance = sum((x - mean_x) * (y - mean_y) for x, y in values) / len(values)
            variance_x = sum((x - mean_x) ** 2 for x, _ in values) / len(values)
            variance_y = sum((y - mean_y) ** 2 for _, y in values) / len(values)
            correlations[scenario] = covariance / (variance_x * variance_y) ** 0.5
        self.assertGreater(correlations["informative"], 0.25)
        self.assertLess(correlations["misleading"], -0.25)
        self.assertLess(abs(correlations["uninformative"]), 0.15)
        self.assertLess(abs(correlations["permuted"]), 0.15)

    def test_familiarity_scenarios_do_not_change_assessments_or_hidden_mastery(self):
        reference = generate(50, 123, "informative")
        for scenario in ("uninformative", "misleading", "permuted"):
            generated = generate(50, 123, scenario)
            self.assertEqual(generated[0], reference[0])
            self.assertEqual(generated[2], reference[2])
            self.assertEqual(generated[3], reference[3])

    def test_score_band_boundaries_are_score_derived(self):
        self.assertEqual(score_band(0, 20), "very_weak")
        self.assertEqual(score_band(5, 20), "very_weak")
        self.assertEqual(score_band(6, 20), "weak")
        self.assertEqual(score_band(9, 20), "weak")
        self.assertEqual(score_band(10, 20), "passed")
        self.assertEqual(score_band(15, 20), "passed")
        self.assertEqual(score_band(16, 20), "mastered")
        self.assertEqual(score_band(20, 20), "mastered")

    def test_comprehensive_assessment_has_forty_five_questions(self):
        learners, _, observations, _ = generate(50, 123)
        learner_id = learners[0]["learner_id"]
        rows = [row for row in observations if row["learner_id"] == learner_id]
        self.assertEqual(sum(row["assessment_block"] == "baseline" for row in rows), 45)
        self.assertEqual(sum(row["assessment_block"] == "final" for row in rows), 45)

    def test_formative_and_retest_assessments_have_twenty_questions(self):
        learners, _, observations, _ = generate(50, 123)
        learner_id = learners[0]["learner_id"]
        rows = [row for row in observations if row["learner_id"] == learner_id]
        for block in ["formative_1", "formative_2", "formative_3", "formative_4", "targeted_retest"]:
            self.assertEqual(sum(row["assessment_block"] == block for row in rows), 20)

    def test_metadata_baseline_bands_can_be_recomputed_from_observations(self):
        learners, _, observations, _ = generate(50, 123)
        observed = Counter()
        for learner in learners:
            rows = [r for r in observations if r["learner_id"] == learner["learner_id"] and r["assessment_block"] == "baseline"]
            correct = sum(int(r["correct"]) for r in rows)
            observed[score_band(correct, len(rows))] += 1
        self.assertEqual(sum(observed.values()), 50)
        self.assertGreaterEqual(len(observed), 2)


class BayesianMvpTests(unittest.TestCase):
    def test_beta_one_one_posterior_mean(self):
        self.assertAlmostEqual(posterior_mean(1.0, 1.0, 0, 0), 0.5)
        self.assertAlmostEqual(posterior_mean(1.0, 1.0, 8, 10), 9 / 12)

    def test_posteriors_carry_forward_between_blocks(self):
        rows = [
            {"learner_id": "L001", "assessment_block": "baseline", "concept": "addition", "correct": "2"},
            {"learner_id": "L001", "assessment_block": "baseline", "concept": "addition", "correct": "0"},
            {"learner_id": "L001", "assessment_block": "formative_1", "concept": "addition", "correct": "1"},
        ]
        results = sequential_posteriors(rows)
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["posterior_alpha"], 3.0)
        self.assertEqual(results[0]["posterior_beta"], 1.0)
        self.assertEqual(results[0]["score_band"], "mastered")
        self.assertEqual(results[1]["prior_alpha"], 3.0)
        self.assertEqual(results[1]["prior_beta"], 1.0)

    def test_strong_advanced_evidence_can_trigger_prerequisite_retest(self):
        rows = [
            {"learner_id": "L001", "assessment_block": "formative_1", "concept": "multiplication", "correct": "0"},
            {"learner_id": "L001", "assessment_block": "formative_1", "concept": "multiplication", "correct": "0"},
            {"learner_id": "L001", "assessment_block": "formative_1", "concept": "division", "correct": "1"},
            {"learner_id": "L001", "assessment_block": "formative_1", "concept": "division", "correct": "1"},
            {"learner_id": "L001", "assessment_block": "formative_1", "concept": "division", "correct": "1"},
            {"learner_id": "L001", "assessment_block": "formative_1", "concept": "division", "correct": "1"},
        ]
        recs = recommend_retests(sequential_posteriors(rows))
        self.assertEqual(recs[0]["concept_to_retest"], "multiplication")
        self.assertEqual(recs[0]["evidence_concept"], "division")


if __name__ == "__main__":
    unittest.main()
