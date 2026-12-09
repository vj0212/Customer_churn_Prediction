"""Level 1–2 business rules and economics are independent of churn outcomes."""
import unittest
import numpy as np
import pandas as pd

from churn_platform.economics import (
    ACTIONS, Assumptions, eligible_actions, action_candidates,
    plan_portfolio, choose_contacts, capacity_results, monte_carlo,
)


class EconomicsTests(unittest.TestCase):
    def setUp(self):
        self.rows = pd.DataFrame({
            "customerID": ["A", "B", "C", "D"],
            "tenure": [2, 60, 15, 4],
            "MonthlyCharges": [100., 25., 85., 45.],
            "Contract": ["Month-to-month", "Two year", "One year", "Month-to-month"],
            "InternetService": ["Fiber optic", "DSL", "Fiber optic", "No"],
            "TechSupport": ["No", "Yes", "No", "No internet service"],
            "gender": ["Male", "Female", "Female", "Male"],
            "SeniorCitizen": [0, 1, 1, 0],
            "Churn": [1, 0, 1, 1],
        })
        self.scored = pd.DataFrame({
            "customerID": ["A", "B", "C", "D"],
            "churn_probability": [.90, .01, .70, .40],
        })

    def test_rule_hypotheses_and_no_contact(self):
        best = action_candidates({**self.rows.iloc[0].to_dict(),
                                  "churn_probability": .90})[0]
        self.assertEqual(best["action"], "plan_review")
        low = action_candidates({**self.rows.iloc[1].to_dict(),
                                 "churn_probability": .01})[0]
        self.assertEqual(low["action"], "no_contact")
        self.assertEqual(len(ACTIONS), 4)

    def test_target_labels_and_demographics_never_affect_decisions(self):
        first = plan_portfolio(self.rows, self.scored)
        changed = self.rows.copy()
        changed["Churn"] = 1 - changed["Churn"]
        changed["gender"] = ["Female", "Male", "Male", "Female"]
        changed["SeniorCitizen"] = 1 - changed["SeniorCitizen"]
        second = plan_portfolio(changed, self.scored)
        pd.testing.assert_frame_equal(first, second)

    def test_capacity_no_contact_and_determinism(self):
        plan = plan_portfolio(self.rows, self.scored)
        self.assertTrue((plan.modeled_net >= 0).all())
        self.assertEqual(len(choose_contacts(plan, 0)), 0)
        picked = choose_contacts(plan, 2)
        self.assertLessEqual(len(picked), 2)
        self.assertTrue((picked.modeled_net > 0).all())
        curves = capacity_results(plan)
        self.assertEqual(len(curves), 21)
        self.assertEqual(curves.loc[curves.capacity == 0, "modeled_net"].sum(), 0.)
        self.assertEqual(monte_carlo(picked), monte_carlo(picked))

    def test_invalid_input_and_parameters(self):
        for value in [-.2, 1.1, float("nan")]:
            with self.assertRaises(ValueError):
                Assumptions(margin=value)
        with self.assertRaises(ValueError):
            Assumptions(effect_multiplier=-1)
        broken = self.scored.copy()
        broken.loc[0, "churn_probability"] = float("nan")
        with self.assertRaises(ValueError):
            plan_portfolio(self.rows, broken)
        with self.assertRaises(ValueError):
            choose_contacts(plan_portfolio(self.rows, self.scored), -1)
        with self.assertRaises(ValueError):
            choose_contacts(plan_portfolio(self.rows, self.scored), 2, "no_such_policy")

    def test_only_features_needed_for_action_eligibility(self):
        row = self.rows.iloc[0]
        self.assertEqual(eligible_actions(row),
                         ["care_check", "onboarding", "service_review", "plan_review"])


if __name__ == "__main__":
    unittest.main()
