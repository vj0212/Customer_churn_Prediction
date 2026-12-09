"""CI: independent leakage checks, subgroup denominators and release startup."""
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from churn_platform.api import app, create_app
from churn_platform.monitoring import (
    audit_monitoring, numeric_psi, categorical_tvd,
)
from churn_platform.release import verify_release, checksum

report = json.loads(Path("generated/monitoring/summary.json").read_text())
fresh = audit_monitoring()
assert fresh == report
assert report["development_reference_rows"] == 5634
assert report["candidate_rows"] == report["holdout_rows"] == 1409
assert not any("customerID" in str(key) for key in report.keys())
assert set(report["subgroups"]) == {"gender", "SeniorCitizen", "Contract"}
for col, groups in report["subgroups"].items():
    assert sum(group["n"] for group in groups.values()) == 1409, col
    for label, group in groups.items():
        if group["suppressed_insufficient_support"]:
            assert group["recall"] is None
            assert group["precision"] is None
            assert group["average_precision"] is None
        else:
            assert group["recall"] is not None and 0 <= group["recall"] <= 1
            assert group["precision"] is not None and 0 <= group["precision"] <= 1
            assert group["average_precision"] is not None
for filename in ("input_distributions.svg", "subgroup_recall.svg"):
    p = Path("generated/monitoring") / filename
    assert p.stat().st_size > 1800 and "<svg" in p.read_text()
    assert filename in Path("generated/monitoring/interpretation.md").read_text()

manifest = verify_release()
assert manifest["selected_model"] == "LogisticRegression"
assert manifest["holdout_rows"] == 1409
assert manifest["artifact_sha256"]["model"] == checksum("best_churn_model.pkl")
with TestClient(app) as client:
    assert client.get("/health").status_code == 200

# Importantly, invalid model artifacts are rejected before unpickling.
from tempfile import TemporaryDirectory
with TemporaryDirectory() as work:
    corrupt = Path(work) / "model.pkl"
    corrupt.write_bytes(Path("best_churn_model.pkl").read_bytes() + b"tampered")
    isolated = create_app(model_path=str(corrupt))
    try:
        with TestClient(isolated):
            raise AssertionError("Mismatched model bytes must fail closed")
    except ValueError as exc:
        assert "SHA-256 mismatch" in str(exc), exc

print(json.dumps({
    "subgroups_audited": {k: len(v) for k, v in report["subgroups"].items()},
    "threshold": report["threshold"],
    "comparison_rows": report["candidate_rows"],
    "distribution_checks": report["input_distribution_checks"],
    "review_required": report["review_required"],
    "verified_release_artifacts": list(manifest["artifact_sha256"]),
}, indent=2))
