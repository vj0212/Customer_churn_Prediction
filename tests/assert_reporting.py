"""Verify gallery assets and numerical lineage, including optional checked-in SVGs."""
import json
import math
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
    if committed.exists():
        assert committed.read_bytes() == path.read_bytes(), f"Figure drift: {name}"
for filename in ("metrics.json", "interpretation.md"):
    committed = Path("docs/figures") / filename
    if committed.exists():
        assert committed.read_bytes() == (generated / filename).read_bytes(), f"Documentation drift: {filename}"
for k in ("5","10","20"):
    for policy in ("risk", "risk_times_monthly_charge"):
        d = value["top_k"][k][policy]
        assert d["observed_churners"] <= d["targeted_customers"]
        assert d["observed_churn_monthly_charge_sum"] <= d["targeted_monthly_charge_sum"]
print("Batch 7 eight SVG graphics and numerical explanations verified.")
