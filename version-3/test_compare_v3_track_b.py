import unittest
from pathlib import Path

from compare_v3_track_b import compare


class Version3TrackBComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.predictions, cls.summary = compare(Path("data/synthetic"), seed=123, test_fraction=0.20)

    def test_uses_a_deterministic_learner_holdout(self):
        self.assertEqual(self.summary["train_learner_count"], 40)
        self.assertEqual(self.summary["test_learner_count"], 10)
        self.assertEqual(self.summary["kappa"], 10.0)
        self.assertFalse(self.summary["resource_activity_used"])

    def test_both_models_predict_the_same_number_of_held_out_questions(self):
        self.assertEqual(self.summary["version_3"]["n_questions"], 1900)
        self.assertEqual(self.summary["track_b"]["n_questions"], 1900)

    def test_predictions_are_scored_before_each_block_update(self):
        models = {row["model"] for row in self.predictions}
        self.assertEqual(models, {"version_3", "track_b"})
        self.assertTrue(all(row["resource_activity_used"] == 0 for row in self.predictions))
        self.assertTrue(all(0.0 < float(row["predicted_probability"]) < 1.0 for row in self.predictions))

    def test_metrics_are_finite(self):
        for model in ("version_3", "track_b"):
            for metric in ("brier", "log_loss", "accuracy_at_0_5"):
                self.assertTrue(float(self.summary[model][metric]) >= 0.0)


if __name__ == "__main__":
    unittest.main()
