"""Focused tests for decision rules and score diagnostics."""
import unittest
import numpy as np
from churn_platform.decision import (
    choose_threshold, top_k_metrics, decision_metrics, probability_diagnostics,
)


class DecisionTests(unittest.TestCase):
    def test_threshold_never_uses_hidden_labels(self):
        selected = choose_threshold([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8])
        self.assertEqual(selected["threshold"], 0.8)
        self.assertAlmostEqual(selected["development_f2"], 1)

    def test_topk_recall_and_lift(self):
        data = top_k_metrics([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.6], fractions=(0.5,))
        self.assertEqual(data["50"]["targeted_customers"], 2)
        self.assertEqual(data["50"]["observed_churners"], 1)
        self.assertAlmostEqual(data["50"]["precision_at_k"], 0.5)
        self.assertAlmostEqual(data["50"]["recall_at_k"], 0.5)
        self.assertAlmostEqual(data["50"]["lift_at_k"], 1.0)

    def test_f2_and_invalid_threshold_inputs(self):
        result = decision_metrics([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.6], 0.7)
        self.assertAlmostEqual(result["f2"], 10 / 11)
        with self.assertRaises(ValueError):
            choose_threshold([1, 0], [0.8, float("nan")])
        with self.assertRaises(ValueError):
            choose_threshold([1], [1.2])

    def test_probabilities_are_not_labels(self):
        result = probability_diagnostics([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8])
        self.assertTrue(0 <= result["brier_score"] <= 1)
        self.assertTrue(result["roc_auc"] == 1.0)

if __name__ == "__main__":
    unittest.main()
