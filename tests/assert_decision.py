"""Independent CI checks for decision analysis integrity and customer alignment."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from churn_platform.data import load_data
from churn_platform.inference import predict_churn

base = Path(__file__).resolve().parents[1]
decision = json.loads((base / "decision_results.json").read_text())
reference = json.loads((base / "evaluation_results.json").read_text())
base_predictions = pd.read_csv(base / "customer_predictions.csv")
targeting = pd.read_csv(base / "retention_targeting.csv")
threshold = decision["development_threshold_selection"]["threshold"]
assert decision["methodology"]["holdout_used_for_selection"] is False
assert 0 < threshold <= 1
assert len(base_predictions) == len(targeting) == reference["test_rows"]
assert targeting.customerID.equals(base_predictions.customerID)
np.testing.assert_allclose(targeting.churn_probability, base_predictions.churn_probability)
np.testing.assert_array_equal(
    targeting.churn_prediction.to_numpy(),
    (base_predictions.churn_probability.to_numpy() >= threshold).astype(int),
)
baseline = decision["holdout_default_decision"]
selected = decision["holdout_development_selected_decision"]
assert baseline["threshold"] == 0.5
np.testing.assert_allclose(
    [baseline["precision"], baseline["recall"]],
    [reference["test_metrics"]["precision"], reference["test_metrics"]["recall"]],
)
for part in ("development_probability_diagnostics", "holdout_probability_diagnostics"):
    values = decision[part]
    assert all(np.isfinite(list(values.values())))
    assert 0 <= values["brier_score"] <= 1
for detail in decision["holdout_top_k"].values():
    assert 0 <= detail["precision_at_k"] <= 1
    assert 0 <= detail["recall_at_k"] <= 1
    assert detail["targeted_customers"] <= reference["test_rows"]
print("Batch 3 decision analysis invariants passed.")
