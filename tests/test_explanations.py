"""Small fitted synthetic pipeline: verify exact logit decomposition."""
import unittest

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from churn_platform.explanations import linear_contributions, explain_rows


class ExplanationTests(unittest.TestCase):
    def setUp(self):
        self.X = pd.DataFrame({
            "tenure": [1, 2, 3, 6, 8, 11, 14, 20, 29, 35, 40, 50],
            "MonthlyCharges": [92, 86, 88, 65, 81, 55, 79, 52, 48, 45, 60, 28],
        })
        self.y = [1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0]

    def pipeline(self, classifier):
        model = Pipeline([
            ("features", "passthrough"),
            ("preprocessing", ColumnTransformer([
                ("num", StandardScaler(), ["tenure", "MonthlyCharges"]),
            ])),
            ("classifier", classifier),
        ])
        return model.fit(self.X, self.y)

    def test_exact_additivity_and_probability(self):
        model = self.pipeline(LogisticRegression(max_iter=300, random_state=42))
        actual = linear_contributions(model, self.X)
        np.testing.assert_allclose(
            actual["baseline_log_odds"] + actual["contributions"].sum(axis=1),
            model.decision_function(self.X), rtol=1e-12, atol=1e-10
        )
        np.testing.assert_allclose(
            actual["probabilities"], model.predict_proba(self.X)[:, 1]
        )
        explained = explain_rows(model, self.X, top_n=1)
        self.assertEqual(len(explained), len(self.X))
        for row in explained:
            total = (row["baseline_log_odds"] +
                     sum(x["log_odds_contribution"] for x in
                         row["top_risk_increasing"] + row["top_risk_decreasing"]) +
                     row["other_feature_log_odds_contribution"])
            self.assertAlmostEqual(total, row["model_log_odds"], places=10)

    def test_model_type_and_top_n_validation(self):
        forest = self.pipeline(RandomForestClassifier(n_estimators=10, random_state=42))
        with self.assertRaisesRegex(ValueError, "LogisticRegression"):
            linear_contributions(forest, self.X)
        model = self.pipeline(LogisticRegression(max_iter=300))
        for n in (0, 21, 2.5):
            with self.assertRaisesRegex(ValueError, "top_n"):
                explain_rows(model, self.X, top_n=n)
        with self.assertRaisesRegex(ValueError, "non-empty"):
            linear_contributions(model, self.X.head(0))


if __name__ == "__main__":
    unittest.main()
