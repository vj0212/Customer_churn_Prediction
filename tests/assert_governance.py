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
assert manifest["version"] == 2
assert manifest["model_score_verified"] is True
from churn_platform.release import create_manifest, verify_model_evidence
verified_error = verify_model_evidence(
    joblib.load("best_churn_model.pkl"),
    json.loads(Path("evaluation_results.json").read_text()),
)
assert verified_error < 1e-6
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

# Validate published monitoring assets against freshly generated evidence.
# Floats may vary in last digits across equivalent CI executions.
import xml.etree.ElementTree as ET

def same_value(left, right, label="monitoring"):
    if isinstance(left, dict):
        assert isinstance(right, dict) and left.keys() == right.keys(), label
        for key in left:
            same_value(left[key], right[key], label + "." + key)
    elif isinstance(left, list):
        assert isinstance(right, list) and len(left) == len(right), label
        for i, (a, b) in enumerate(zip(left, right)):
            same_value(a, b, label + "." + str(i))
    elif isinstance(left, (int, float)) and not isinstance(left, bool):
        assert isinstance(right, (int, float)) and math.isclose(
            left, right, rel_tol=1e-6, abs_tol=1e-7
        ), f"Substantive monitoring metric drift: {label}: {left} vs {right}"
    else:
        assert left == right, label

published = Path("docs/monitoring")
assert (published / "summary.json").is_file()
assert (published / "interpretation.md").is_file()
same_value(json.loads((published / "summary.json").read_text()), report)
assert (published / "interpretation.md").read_text() == Path("generated/monitoring/interpretation.md").read_text()
for name in ("input_distributions.svg", "subgroup_recall.svg"):
    previous = ET.parse(published / name)
    current = ET.parse(Path("generated/monitoring") / name)
    def svg_labels(tree):
        return [str(node.text) for node in tree.iter()
                if node.tag.endswith("}text") and node.text]
    assert svg_labels(previous) == svg_labels(current), name
print("Published monitoring figures, interpretation and numeric provenance verified.")

# A different (but valid) logistic estimator cannot be accepted simply because
# someone has rebuilt the self-issued release manifest around its new hash.
import copy
with TemporaryDirectory() as work:
    changed = copy.deepcopy(joblib.load("best_churn_model.pkl"))
    changed.named_steps["classifier"].intercept_[0] += 0.8
    candidate = Path(work) / "different_model.pkl"
    joblib.dump(changed, candidate)
    try:
        create_manifest(model_path=candidate, output=None)
    except ValueError as exc:
        assert "probability mismatch" in str(exc) or "holdout metric mismatch" in str(exc)
    else:
        raise AssertionError("Modified model must fail frozen score challenge")

print("Independent golden model fingerprint and holdout metric parity verified.")
