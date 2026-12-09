"""Synthetic randomized experiment: learn causal benefit only from its own data."""
import unittest
import numpy as np
from churn_platform.uplift import (
    FEATURES, synthetic_randomized_trial, fit_t_learner, predict_uplift,
    randomized_ate_with_ci, synthetic_policy_value,
)


class UpliftTests(unittest.TestCase):
    def test_randomization_and_known_heterogeneity(self):
        sample = synthetic_randomized_trial(5000)
        self.assertTrue(.45 < sample.assigned_treatment.mean() < .55)
        self.assertTrue((sample.oracle_true_uplift > 0).all())
        self.assertTrue((sample.oracle_true_uplift <= .27).all())
        self.assertTrue(all(col not in FEATURES for col in
                            ["observed_churn", "assigned_treatment", "oracle_true_uplift"]))
        self.assertGreater(sample.loc[sample.service_issue == 1, "oracle_true_uplift"].mean(),
                           sample.loc[sample.service_issue == 0, "oracle_true_uplift"].mean())

    def test_learner_uses_only_pretreatment_features_and_outcomes(self):
        trial = synthetic_randomized_trial(1600)
        models = fit_t_learner(trial.iloc[:1100])
        original = predict_uplift(models, trial.iloc[1100:])
        altered = trial.iloc[1100:].copy()
        altered["oracle_true_uplift"] = 1000.
        altered["observed_churn"] = 1 - altered["observed_churn"]
        np.testing.assert_array_equal(original, predict_uplift(models, altered))
        self.assertEqual(len(original), 500)
        self.assertTrue(np.isfinite(original).all())
        risk = models[0].predict_proba(trial.iloc[1100:][list(FEATURES)])[:, 1]
        policy = synthetic_policy_value(trial.iloc[1100:], original, risk)
        self.assertEqual(policy[0]["true_synthetic_expected_net"], 0.)
        self.assertEqual(len(policy), 4)

    def test_ate_interval_and_required_randomized_support(self):
        trial = synthetic_randomized_trial(1200)
        ate = randomized_ate_with_ci(trial)
        self.assertEqual(ate["randomized_control_n"] + ate["randomized_treated_n"], len(trial))
        self.assertLess(ate["normal_95_ci_low"], ate["normal_95_ci_high"])
        with self.assertRaises(ValueError):
            synthetic_randomized_trial(50)
        with self.assertRaises(ValueError):
            fit_t_learner(trial.loc[trial.assigned_treatment == 0])


if __name__ == "__main__":
    unittest.main()
