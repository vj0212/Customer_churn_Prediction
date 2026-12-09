import tempfile
import unittest
from pathlib import Path

import pandas as pd
from churn_platform.value import analyze_value
from churn_platform.mart import SOURCE


class ValueTests(unittest.TestCase):
    def test_real_source_contract_aggregate(self):
        # This requires the real, checked-in dataset, not synthetic examples.
        raw = pd.read_csv(SOURCE)
        grouped = raw.groupby("Contract")["Churn"].apply(
            lambda x: int(x.eq("Yes").sum())
        )
        self.assertEqual(grouped.to_dict(), {
            "Month-to-month": 1655, "One year": 166, "Two year": 48,
        })

    def test_risk_vs_charge_ordering(self):
        # Full source still defines valid IDs; selected IDs are a mock holdout.
        raw = pd.read_csv(SOURCE).head(20)
        frame = pd.DataFrame({
            "customerID": raw.customerID,
            "churn_probability": [0.95, 0.80, 0.10] + [0.05] * 17,
        })
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / "predictions.csv"
            frame.to_csv(target, index=False)
            result = analyze_value(SOURCE, target, fractions=(.10,))
        self.assertEqual(result["top_k"]["10"]["risk"]["targeted_customers"], 2)
        self.assertFalse(result["methodology"]["policy_selection_based_on_holdout"])

    def test_invalid_and_duplicate_predictions_fail(self):
        raw = pd.read_csv(SOURCE)
        frame = pd.DataFrame({"customerID": [raw.customerID.iloc[0]] * 2,
                              "churn_probability": [0.8, 0.5]})
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bad.csv"
            frame.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "unique"):
                analyze_value(SOURCE, path)
