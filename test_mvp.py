import csv
import tempfile
import unittest
from pathlib import Path

from bayesian_mvp import posterior_mean, recommend_retests, sequential_posteriors
from synthetic_mvp import ARCHETYPE_COUNTS, BASELINE_BLUEPRINT, FORMATIVE_BLUEPRINTS, generate


class SyntheticMvpTests(unittest.TestCase):
    def test_generates_exactly_fifty_learners_with_declared_archetypes(self):
        learners, familiarity, observations, truth = generate(50, 123)
        self.assertEqual(len(learners), 50)
        counts = {}
        for learner in learners:
            counts[learner["archetype"]] = counts.get(learner["archetype"], 0) + 1
        self.assertEqual(counts, ARCHETYPE_COUNTS)
        self.assertEqual(len(familiarity), 50 * 12)
        self.assertTrue(observations)
        self.assertTrue(truth)

    def test_comprehensive_assessment_has_forty_five_questions(self):
        learners, _, observations, _ = generate(50, 123)
        rows = [row for row in observations if row["learner_id"] == learners[0]["learner_id"]]
        baseline = [row for row in rows if row["assessment_block"] == "baseline"]
        final = [row for row in rows if row["assessment_block"] == "final"]
        self.assertEqual(len(baseline), 45)
        self.assertEqual(len(final), 45)

    def test_formative_and_retest_assessments_have_twenty_questions(self):
        learners, _, observations, _ = generate(50, 123)
        learner_id = learners[0]["learner_id"]
        rows = [row for row in observations if row["learner_id"] == learner_id]
        for block in ["formative_1", "formative_2", "formative_3", "formative_4", "targeted_retest"]:
            self.assertEqual(sum(row["assessment_block"] == block for row in rows), 20)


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
        self.assertEqual(results[0]["prior_alpha"], 1.0)
        self.assertEqual(results[0]["posterior_alpha"], 3.0)
        self.assertEqual(results[0]["posterior_beta"], 1.0)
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
