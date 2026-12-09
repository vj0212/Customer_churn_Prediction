"""Cross-module: actual Telco holdout / hypothetical decisions / synthetic trial."""
import json
import math
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient
from churn_platform.api import app
from churn_platform.economics import (
    Assumptions, capacity_results, choose_contacts, make_report,
    monte_carlo, plan_portfolio,
)
from churn_platform.uplift import run_demo

economics = json.loads(Path("generated/economics/summary.json").read_text())
uplift = json.loads(Path("generated/uplift/summary.json").read_text())
reference = pd.read_csv("retention_targeting.csv")
assert economics["population"] == len(reference) == 1409
assert economics["observed_churn_used_for_decisions"] is False
assert economics["top_10_percent"]["capacity"] == math.ceil(1409*.1)
assert economics["top_10_percent"]["contacts"] <= 141
assert economics["top_10_percent"]["modeled_net"] >= 0
assert economics["top_10_percent"]["modeled_gross"] >= economics["top_10_percent"]["modeled_cost"]
assert len(economics["segment_scenarios"]) >= 6
assert all(x["modeled_net_if_all_positive_offers"] >= 0 for x in economics["segment_scenarios"].values())
assert set(economics["action_counts"]).issubset(
    {"onboarding", "service_review", "plan_review", "care_check", "no_contact"}
)
assert uplift["experimental_data"].startswith("SYNTHETIC")
assert uplift["train_n"] + uplift["heldout_n"] == 6500
assert uplift["actual_effect_data_used_for_fit"] is False
assert len(uplift["synthetic_policy_value"]) == 4
assert math.isfinite(uplift["heldout_cate_rmse_against_known_simulator_truth"])
assert uplift["randomized_ate"]["randomized_control_n"] + uplift["randomized_ate"]["randomized_treated_n"] == uplift["heldout_n"]

for folder, figures in {
    "economics": ["profit_vs_capacity.svg", "break_even.svg", "action_mix.svg", "segment_scenarios.svg", "scenario_uncertainty.svg"],
    "uplift": ["uplift_deciles.svg", "synthetic_policy_value.svg"],
}.items():
    root = Path("generated") / folder
    desc = (root / "interpretation.md").read_text()
    for name in figures:
        svg = (root / name).read_text()
        assert "<svg" in svg and "</svg>" in svg and len(svg) > 2000
        assert name in desc

from churn_platform.contracts import Customer
raw = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
raw["TotalCharges"] = pd.to_numeric(raw["TotalCharges"], errors="coerce")
record = json.loads(raw.iloc[[0]].drop(columns=["Churn"]).to_json(orient="records"))[0]
with TestClient(app) as client:
    resp = client.post("/retention/plan", json={"customers": [record], "capacity": 1})
    assert resp.status_code == 200, resp.text
    payload = resp.json()
    score = client.post("/predict", json=record)
    assert score.status_code == 200
    assert math.isclose(
        score.json()["churn_probability"],
        payload["customers"][0]["churn_probability"], rel_tol=1e-12
    )
    assert payload["validated_treatment_effect"] is False
    assert payload["actual_profit_measured"] is False
    assert payload["recommended_contacts"] <= 1
    assert client.post("/retention/plan", json={"customers": [record,record], "capacity": 1}).status_code == 422
    assert client.post("/retention/plan", json={"customers": [record], "capacity": 2}).status_code == 422
print(json.dumps({
    "source_scope": economics["source"],
    "top_10": economics["top_10_percent"],
    "action_mix": economics["action_counts"],
    "synthetic_ate": uplift["randomized_ate"],
    "synthetic_cate_rmse": uplift["heldout_cate_rmse_against_known_simulator_truth"],
    "synthetic_values": uplift["synthetic_policy_value"],
    "figures": 7, "api": "/retention/plan"
}, indent=2))
