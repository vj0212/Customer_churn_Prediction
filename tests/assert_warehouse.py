"""Full-dataset warehouse checks plus SQL/Python feature parity."""
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from churn_platform.warehouse import SERVICE_COLUMNS

root = Path(__file__).resolve().parents[1]
folder = root / "warehouse_outputs"
source = pd.read_csv(root / "WA_Fn-UseC_-Telco-Customer-Churn.csv")
source["TotalCharges"] = pd.to_numeric(source["TotalCharges"], errors="coerce")
exported = pd.read_csv(folder / "customer_model_input.csv")
scoring = pd.read_csv(folder / "customer_scoring_input.csv")
mart = pd.read_csv(folder / "customer_intelligence_mart.csv")
cohorts = pd.read_csv(folder / "observed_churn_cohorts.csv")
report = json.loads((folder / "warehouse_validation.json").read_text())
initial = json.loads((folder / "warehouse_initial_validation.json").read_text())

assert initial["mode"] == "built"
assert report["mode"] == "reused"
assert source["customerID"].is_unique
assert report["source_rows"] == len(source) == len(exported) == len(scoring) == len(mart)
assert report["table_row_counts"]["bridge_customer_service"] == len(source) * len(SERVICE_COLUMNS)
assert report["missing_source_total_charges"] == source["TotalCharges"].isna().sum()
assert report["observed_churners"] == source.Churn.eq("Yes").sum()
assert report["source_snapshot_date"] is None
assert report["dataset_kind"] == "cross_sectional_snapshot"
pd.testing.assert_frame_equal(exported, source, check_dtype=False, atol=1e-9)
assert "Churn" not in scoring.columns
assert "Churn" not in mart.columns
assert "churned" not in mart.columns
assert list(scoring.columns) == list(source.columns.drop("Churn"))
pd.testing.assert_frame_equal(scoring, source.drop(columns="Churn"), check_dtype=False, atol=1e-9)
assert mart.customerID.equals(source.customerID)

# Deterministic feature cross-check against the original Python implementation.
active = source[[name for name in SERVICE_COLUMNS if name != "InternetService"]].eq("Yes").sum(axis=1)
active += source.InternetService.isin(["DSL", "Fiber optic"]).astype(int)
np.testing.assert_array_equal(mart.ServiceCount.to_numpy(), active.to_numpy())
bins = np.where(source.tenure.le(6), "New", np.where(source.tenure.le(24), "Mid", "Loyal"))
np.testing.assert_array_equal(mart.TenureSegment.to_numpy(), bins)
np.testing.assert_allclose(mart.HistoricalRevenueProxy, source.MonthlyCharges * source.tenure)
assert int(cohorts.customers.sum()) == len(source), "A cohort below the privacy threshold was excluded"
assert int(cohorts.observed_churners.sum()) == int(source.Churn.eq("Yes").sum())

with sqlite3.connect(folder / "customer_warehouse.sqlite") as connection:
    connection.execute("PRAGMA foreign_keys=ON")
    assert not connection.execute("PRAGMA foreign_key_check").fetchall()
    assert connection.execute("SELECT COUNT(*) FROM fact_churn_label").fetchone()[0] == len(source)
    assert connection.execute("SELECT COUNT(*) FROM source_manifest").fetchone()[0] == 1
print(json.dumps({
    "warehouse_rows": len(source),
    "service_bridge_rows": report["table_row_counts"]["bridge_customer_service"],
    "cohort_count": len(cohorts),
    "observed_churners": report["observed_churners"],
    "source_total_charges_missing": report["missing_source_total_charges"],
    "source_sha256": report["source_sha256"],
    "relational_integrity": "passed",
    "raw_model_input_parity": "passed",
    "sql_python_feature_parity": "passed"
}, indent=2))
