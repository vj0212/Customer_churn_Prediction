"""Integration tests for SQL mart grain, source validation and features."""
import tempfile
import unittest
from pathlib import Path
import pandas as pd
import numpy as np
from churn_platform.mart import build_mart, validate_source, SOURCE
from churn_platform.features import ChurnFeatures

class MartTests(unittest.TestCase):
    def test_full_source_grain_and_sql_semantics(self):
        mart, report = build_mart()
        self.assertEqual(len(mart), 7043)
        self.assertEqual(report["source_rows"], report["mart_rows"])
        self.assertEqual(report["distinct_customers"], len(mart))
        self.assertTrue(mart.customer_id.is_unique)
        self.assertEqual(report["missing_total_charges"], report["zero_tenure_customers"])
        self.assertGreater(report["total_monthly_charges"], 0)
        self.assertTrue((mart["service_count"] >= 0).all())

    def test_sql_matches_train_transform_features(self):
        raw = pd.read_csv(SOURCE)
        loaded = raw.drop(columns=["Churn", "customerID"])
        transformed = ChurnFeatures().fit(loaded).transform(loaded)
        mart, _ = build_mart()
        alignment = mart.set_index("customer_id").loc[raw["customerID"]].reset_index()
        np.testing.assert_array_equal(alignment["service_count"], transformed["ServiceCount"])
        np.testing.assert_allclose(alignment["historical_revenue_proxy"], transformed["HistoricalRevenue"])
        np.testing.assert_allclose(
            alignment["spending_ratio"].to_numpy(dtype=float),
            transformed["SpendingRatio"].to_numpy(dtype=float),
            equal_nan=True,
            rtol=1e-12,
        )
        self.assertEqual(
            alignment["tenure_segment"].tolist(),
            transformed["TenureSegment"].tolist(),
        )

    def test_bad_keys_and_charges_rejected(self):
        frame = pd.DataFrame({
            "customerID": ["A", "A"],
            "Churn": [0, 1], "tenure": [1, 1],
            "MonthlyCharges": [10, 10], "TotalCharges": [10.0, 10.0],
            "Contract": ["Month-to-month"] * 2,
            "InternetService": ["No"] * 2,
            "PaymentMethod": ["Card"] * 2,
        })
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            validate_source(frame)
        frame.loc[1, "customerID"] = "B"
        frame.loc[1, "MonthlyCharges"] = -2
        with self.assertRaisesRegex(ValueError, "MonthlyCharges"):
            validate_source(frame)

    def test_output_rebuild_deterministic(self):
        with tempfile.TemporaryDirectory() as folder:
            first = Path(folder) / "one.csv"
            second = Path(folder) / "two.csv"
            _, r1 = build_mart(destination=first)
            _, r2 = build_mart(destination=second)
            self.assertEqual(r1, r2)
            self.assertEqual(first.read_bytes(), second.read_bytes())

if __name__ == "__main__":
    unittest.main()
