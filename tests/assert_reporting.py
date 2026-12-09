"""Verify gallery assets and numerical lineage, including optional checked-in SVGs."""
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

from churn_platform.value import analyze_value

generated = Path("generated/figures")
summary = json.loads((generated / "metrics.json").read_text())
value = json.loads(Path("value_results.json").read_text())
assert summary["value"] == value, "Gallery and standalone value report differ"
evaluation = json.loads(Path("evaluation_results.json").read_text())
decision = json.loads(Path("decision_results.json").read_text())
assert summary["model"]["holdout_average_precision"] == evaluation["test_metrics"]["average_precision"]
assert summary["retention"]["default"] == decision["holdout_default_decision"]
assert summary["retention"]["development_selected"] == decision["holdout_development_selected_decision"]
assert len(summary["figure_names"]) == 8
assert summary["value"]["source_customers"] == 7043
assert summary["value"]["holdout_customers"] == 1409
assert summary["value"]["holdout_observed_churners"] == 374
assert sum(int(x["count"]) for x in summary["reliability_bins"]) == 1409
for name in summary["figure_names"]:
    path = generated / (name + ".svg")
    content = path.read_text()
    assert "<svg" in content and "</svg>" in content and len(content) > 1500, name
    assert (name + ".svg") in (generated / "interpretation.md").read_text()
    committed = Path("docs/figures") / (name + ".svg")
    assert committed.exists(), f"Missing versioned evidence: {name}"
    # SVG geometry can differ by subpixel rounding due to minute (1e-12)
    # floating-point differences from fitted scores. Compare chart text and
    # numerical source metrics rather than brittle XML byte equality.
    expected_tree = ET.parse(committed)
    actual_tree = ET.parse(path)
    def labels(tree):
        return [str(node.text) for node in tree.iter()
                if node.tag.endswith("}text") and node.text]
    assert labels(expected_tree) == labels(actual_tree), f"Figure labels drift: {name}"
def numeric_equivalence(a, b, label="root"):
    if isinstance(a, dict):
        assert isinstance(b, dict) and a.keys() == b.keys(), label
        for key in a:
            numeric_equivalence(a[key], b[key], label + "." + key)
    elif isinstance(a, list):
        assert isinstance(b, list) and len(a) == len(b), label
        for i, (left, right) in enumerate(zip(a, b)):
            numeric_equivalence(left, right, label + "." + str(i))
    elif isinstance(a, (float, int)) and not isinstance(a, bool):
        # LogisticRegression fold predictions can differ by ~1e-9 across
        # nominally equivalent CI runs; reporting rounds to >=4 decimals.
        assert isinstance(b, (float, int)) and math.isclose(
            a, b, rel_tol=1e-6, abs_tol=1e-7
        ), f"Numerical chart drift: {label}: {a} vs {b}"
    else:
        assert a == b, f"Chart metadata drift: {label}"

versioned_metrics = Path("docs/figures/metrics.json")
versioned_markdown = Path("docs/figures/interpretation.md")
assert versioned_metrics.is_file() and versioned_markdown.is_file()
numeric_equivalence(json.loads(versioned_metrics.read_text()), summary)
assert versioned_markdown.read_text() == (generated / "interpretation.md").read_text()

for k in ("5","10","20"):
    for policy in ("risk", "risk_times_monthly_charge"):
        d = value["top_k"][k][policy]
        assert d["observed_churners"] <= d["targeted_customers"]
        assert d["observed_churn_monthly_charge_sum"] <= d["targeted_monthly_charge_sum"]
print("Batch 7 eight SVG graphics and numerical explanations verified.")
