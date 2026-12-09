"""Full holdout explanation validation, prediction/API parity, SVG and provenance."""
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from churn_platform.api import app
from churn_platform.explanations import linear_contributions, explain_rows

root = Path("generated/explanations")
summary = json.loads((root / "summary.json").read_text())
evaluation = json.loads(Path("evaluation_results.json").read_text())
assert evaluation["selected_model"] == summary["model"] == "LogisticRegression"
predicted = pd.read_csv("retention_targeting.csv")
raw = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
raw["TotalCharges"] = pd.to_numeric(raw["TotalCharges"], errors="coerce")
aligned = raw.set_index("customerID").loc[predicted.customerID]
frame = aligned.drop(columns=["Churn"])
model = joblib.load("best_churn_model.pkl")
contributions = linear_contributions(model, frame)
np.testing.assert_allclose(contributions["probabilities"], predicted.churn_probability,
                           rtol=1e-10, atol=1e-12)
assert summary["holdout_rows_explained"] == len(frame) == 1409
assert summary["maximum_saved_score_discrepancy"] < 1e-10
local = summary["highest_risk_case_anonymized"]
total = (local["baseline_log_odds"] +
         sum(x["log_odds_contribution"] for x in
             local["top_risk_increasing"] + local["top_risk_decreasing"]) +
         local["other_feature_log_odds_contribution"])
assert math.isclose(total, local["model_log_odds"], abs_tol=1e-10)
assert math.isclose(1/(1+math.exp(-total)), local["churn_probability"], abs_tol=1e-12)
assert "customerID" not in json.dumps(summary)
names = contributions["feature_names"]
for row in summary["top_global_contributions"]:
    assert row["transformed_feature"] in names
    assert row["mean_absolute_log_odds_contribution"] >= 0
assert len(summary["top_global_contributions"]) == 15
for picture in summary["figures"]:
    path = root / picture
    assert path.is_file() and path.stat().st_size > 2500
    assert "<svg" in path.read_text()
    assert picture in (root / "interpretation.md").read_text()

record = json.loads(raw.iloc[[0]].drop(columns=["Churn"]).to_json(orient="records"))[0]
with TestClient(app) as client:
    scored = client.post("/predict", json=record)
    explained = client.post("/explain", json=record)
    assert scored.status_code == explained.status_code == 200, explained.text
    risk = explained.json()
    assert risk["customerID"] == record["customerID"]
    assert math.isclose(risk["churn_probability"], scored.json()["churn_probability"],
                        rel_tol=1e-12, abs_tol=1e-12)
    assert risk["above_threshold"] == scored.json()["above_threshold"]
    assert len(risk["top_risk_increasing"]) <= 6
    assert len(risk["top_risk_decreasing"]) <= 6
    assert client.post("/explain", json=record | {"Churn": "Yes"}).status_code == 422
print(json.dumps({
    "rows_audited": len(frame),
    "max_saved_score_discrepancy": summary["maximum_saved_score_discrepancy"],
    "intercept": summary["fitted_baseline_log_odds"],
    "top_5": summary["top_global_contributions"][:5],
    "local_example_score": local["churn_probability"],
    "explanation_svgs": summary["figures"],
}, indent=2))

# Verify that the published GitHub gallery has not drifted from the current
# mathematically validated explanation outputs. SVG rendering coordinates may
# vary slightly; check semantic labels and nearly equal numeric provenance.
import xml.etree.ElementTree as ET

def approximately_equal(left, right, path="root"):
    if isinstance(left, dict):
        assert isinstance(right, dict) and left.keys() == right.keys(), path
        for key in left:
            approximately_equal(left[key], right[key], path + "." + key)
    elif isinstance(left, list):
        assert isinstance(right, list) and len(left) == len(right), path
        for idx, (l, r) in enumerate(zip(left, right)):
            approximately_equal(l, r, path + "." + str(idx))
    elif isinstance(left, (int, float)) and not isinstance(left, bool):
        assert isinstance(right, (int, float)) and math.isclose(
            left, right, rel_tol=1e-6, abs_tol=1e-7
        ), f"Numeric explanation drift at {path}: {left} vs {right}"
    else:
        assert left == right, path

versioned = Path("docs/explanations")
assert (versioned / "summary.json").is_file()
assert (versioned / "interpretation.md").is_file()
approximately_equal(json.loads((versioned / "summary.json").read_text()), summary)
assert (versioned / "interpretation.md").read_text() == (root / "interpretation.md").read_text()
for name in summary["figures"]:
    old = ET.parse(versioned / name)
    regenerated = ET.parse(root / name)
    def chart_labels(tree):
        return [str(node.text) for node in tree.iter()
                if node.tag.endswith("}text") and node.text]
    assert chart_labels(old) == chart_labels(regenerated), f"Explanatory chart label drift: {name}"
print("Versioned explanation figures and numerical provenance verified.")
