"""Pure-function monitoring and fail-closed release gate unit tests."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from churn_platform.monitoring import (
    categorical_tvd, numeric_psi, subgroup_report, distribution_report,
)
from churn_platform.release import create_manifest, verify_release


class MonitoringTests(unittest.TestCase):
    def test_same_distribution_and_known_shift(self):
        train = np.arange(1, 101)
        self.assertAlmostEqual(numeric_psi(train, train), 0.0, places=12)
        self.assertGreater(numeric_psi(train, train + 200), .20)
        self.assertAlmostEqual(
            categorical_tvd(["Yes"] * 3 + ["No"], ["Yes"] + ["No"] * 3),
            .5, places=12
        )

    def test_bad_monitoring_inputs(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            numeric_psi([1., float("nan")], [1., 2.])
        with self.assertRaisesRegex(ValueError, "20"):
            distribution_report(pd.DataFrame({"tenure": [1]}),
                                pd.DataFrame({"tenure": [1]}))

    def test_rare_groups_suppressed_and_threshold_not_reselected(self):
        frame = pd.DataFrame({
            "gender": ["Male"] * 60 + ["Female"] * 20,
            "SeniorCitizen": [0] * 60 + [1] * 20,
            "Contract": ["Month-to-month"] * 60 + ["One year"] * 20,
        })
        y = np.array([1] * 30 + [0] * 30 + [1] * 10 + [0] * 10)
        p = np.linspace(.1, .8, len(y))
        groups = subgroup_report(y, p, frame, threshold=.5)
        self.assertIsNone(groups["gender"]["Female"]["recall"])
        self.assertEqual(groups["gender"]["Female"]["n"], 20)
        self.assertIsNotNone(groups["gender"]["Male"]["recall"])
        self.assertEqual(sum(g["n"] for g in groups["gender"].values()), 80)

    def test_manifest_rejects_corruption_and_reference_regression(self):
        fixture = json.loads(
            (Path(__file__).parent / "fixtures/batch01_reference.json").read_text()
        )
        eval_report = json.loads(json.dumps(fixture))
        decision = {
            "methodology": {"holdout_used_for_selection": False},
            "development_threshold_selection": {"threshold": .25},
        }
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model, evaluation, policy = (root / "model.pkl", root / "evaluation.json",
                                         root / "decision.json")
            manifest = root / "manifest.json"
            model.write_bytes(b"local trusted illustrative model bytes")
            evaluation.write_text(json.dumps(eval_report))
            policy.write_text(json.dumps(decision))
            args = {
                "model_path": model, "evaluation_path": evaluation,
                "decision_path": policy,
            }
            # This unit uses intentionally fake joblib bytes to test manifest
            # integrity; the full CI integration separately challenges real model
            # probabilities and recomputes holdout metrics.
            with patch("churn_platform.release.joblib.load", return_value=object()), patch(
                "churn_platform.release.verify_model_evidence", return_value=0.0
            ):
                created = create_manifest(**args, output=manifest)
            self.assertEqual(verify_release(**args, manifest_path=manifest),
                             created)
            model.write_bytes(b"tampered data")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                verify_release(**args, manifest_path=manifest)
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                verify_release(**args, manifest_path=manifest)
            model.write_bytes(b"local trusted illustrative model bytes")
            eval_report["test_metrics"]["average_precision"] = .25
            evaluation.write_text(json.dumps(eval_report))
            with self.assertRaisesRegex(ValueError, "regression gate"):
                create_manifest(**args, output=None)


if __name__ == "__main__":
    unittest.main()
