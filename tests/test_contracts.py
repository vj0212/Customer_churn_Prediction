"""Adversarial source and candidate contract tests independent of model training."""
import tempfile
import unittest
from pathlib import Path

import pandas as pd
from pydantic import ValidationError

from churn_platform.contracts import Customer, validate_monitoring_candidate
from churn_platform.data import load_data
from churn_platform.mart import SOURCE


class SharedContracts(unittest.TestCase):
    def setUp(self):
        self.source = pd.read_csv(SOURCE)

    def test_full_source_and_label_integrity(self):
        valid = load_data(SOURCE)
        self.assertEqual(len(valid), 7043)
        self.assertEqual(valid.Churn.sum(), 1869)

    def test_invalid_training_rows_are_rejected(self):
        for column, value in [
            ("Churn", "Maybe"), ("gender", "Unknown"),
            ("Contract", "Lifetime"), ("MonthlyCharges", -4),
            ("tenure", 99), ("MultipleLines", "Impossible"),
        ]:
            broken = self.source.copy()
            broken.loc[0, column] = value
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "source.csv"
                broken.to_csv(path, index=False)
                with self.subTest(column=column), self.assertRaises(ValueError):
                    load_data(path)

    def test_duplicate_ids_and_inconsistent_services(self):
        frame = self.source.copy()
        frame.loc[1, "customerID"] = frame.loc[0, "customerID"]
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "bad.csv"
            frame.to_csv(p, index=False)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                load_data(p)
        frame = self.source.copy()
        frame.loc[0, "PhoneService"] = "No"
        frame.loc[0, "MultipleLines"] = "Yes"
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "bad.csv"
            frame.to_csv(p, index=False)
            with self.assertRaisesRegex(ValueError, "Inconsistent phone"):
                load_data(p)

    def test_candidate_requires_valid_domains(self):
        sample = pd.DataFrame({
            "customerID": ["A", "B"], "tenure": [2, 11],
            "MonthlyCharges": [50.0, 80.0],
            "Contract": ["One year", "Two year"],
            "InternetService": ["DSL", "Fiber optic"],
            "PaymentMethod": ["Mailed check", "Electronic check"],
        })
        valid = validate_monitoring_candidate(sample)
        self.assertEqual(len(valid), 2)
        for col, val in [
            ("tenure", -1), ("tenure", 1.5),
            ("MonthlyCharges", -1), ("MonthlyCharges", float("nan")),
            ("Contract", "Other"), ("InternetService", "Unknown"),
            ("PaymentMethod", "Cash"), ("customerID", ""),
        ]:
            broken = sample.copy()
            # Pandas 3 disallows fractional values in integer-typed columns.\n            if col == "tenure" and isinstance(val, float):\n                broken[col] = broken[col].astype(float)\n            broken.loc[0, col] = val
            with self.subTest(column=col, value=val), self.assertRaises(ValueError):
                validate_monitoring_candidate(broken)
        with self.assertRaises(ValueError):
            validate_monitoring_candidate(sample.assign(Churn=[0, 1]))
