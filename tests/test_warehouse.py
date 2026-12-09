"""Contract, idempotency, label isolation and failed-ingestion tests."""
import sqlite3
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from churn_platform.warehouse import build_warehouse, read_source, SERVICE_COLUMNS

DATA_PATH = Path(__file__).resolve().parents[1] / "WA_Fn-UseC_-Telco-Customer-Churn.csv"


class WarehouseTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root / "source.csv"
        pd.read_csv(DATA_PATH).head(40).to_csv(self.source, index=False)
        self.destination = self.root / "warehouse"

    def test_idempotent_load_and_relational_integrity(self):
        first = build_warehouse(self.source, self.destination)
        self.assertEqual(first["mode"], "built")
        self.assertEqual(first["source_rows"], 40)
        self.assertEqual(first["table_row_counts"]["bridge_customer_service"], 40 * len(SERVICE_COLUMNS))
        self.assertIsNone(first["source_snapshot_date"])
        second = build_warehouse(self.source, self.destination)
        self.assertEqual(second["mode"], "reused")
        self.assertEqual(second["source_sha256"], first["source_sha256"])
        with sqlite3.connect(self.destination / "customer_warehouse.sqlite") as connection:
            self.assertEqual(connection.execute("PRAGMA foreign_key_check").fetchall(), [])
            self.assertNotIn(
                "Churn", [row[1] for row in connection.execute("PRAGMA table_info(v_customer_scoring_input)")]
            )
            self.assertNotIn(
                "churned", [row[1] for row in connection.execute("PRAGMA table_info(v_customer_intelligence)")]
            )

    def test_warehouse_roundtrip(self):
        build_warehouse(self.source, self.destination)
        expected = pd.read_csv(self.source)
        expected["TotalCharges"] = pd.to_numeric(expected["TotalCharges"], errors="coerce")
        actual = pd.read_csv(self.destination / "customer_model_input.csv")
        pd.testing.assert_frame_equal(actual, expected, check_dtype=False, atol=1e-9)

    def test_rejects_duplicate_customer_id_before_database_created(self):
        data = pd.read_csv(self.source)
        data.loc[1, "customerID"] = data.loc[0, "customerID"]
        data.to_csv(self.source, index=False)
        with self.assertRaisesRegex(ValueError, "Duplicate customerID"):
            build_warehouse(self.source, self.destination)
        self.assertFalse((self.destination / "customer_warehouse.sqlite").exists())

    def test_rejects_invalid_service_status(self):
        data = pd.read_csv(self.source)
        data.loc[0, "InternetService"] = "Satellite"
        data.to_csv(self.source, index=False)
        with self.assertRaisesRegex(ValueError, "InternetService"):
            read_source(self.source)

    def test_changed_source_requires_replace(self):
        first = build_warehouse(self.source, self.destination)
        data = pd.read_csv(self.source)
        data.loc[0, "MonthlyCharges"] += 0.01
        data.to_csv(self.source, index=False)
        with self.assertRaisesRegex(ValueError, "differs"):
            build_warehouse(self.source, self.destination)
        replacement = build_warehouse(self.source, self.destination, replace=True)
        self.assertNotEqual(first["source_sha256"], replacement["source_sha256"])
        self.assertEqual(replacement["source_rows"], first["source_rows"])


if __name__ == "__main__":
    unittest.main()
