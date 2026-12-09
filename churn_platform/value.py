"""Cross-sectional customer-value and campaign-priority diagnostics.

NOT a survival model, lifetime value estimate or treatment-effect estimator.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from churn_platform.data import load_data
from churn_platform.mart import SOURCE, validate_source


def _summary(group):
    return {
        "customers": int(len(group)),
        "observed_churners": int(group["Churn"].sum()),
        "observed_churn_rate": float(group["Churn"].mean()),
        "monthly_charge_sum": float(group["MonthlyCharges"].sum()),
        "mean_monthly_charge": float(group["MonthlyCharges"].mean()),
        "historical_revenue_proxy_sum": float(
            (group["MonthlyCharges"] * group["tenure"]).sum()
        ),
    }


def analyze_value(source=SOURCE, predictions="retention_targeting.csv",
                  fractions=(0.05, 0.10, 0.20)):
    """Evaluate *fixed* risk and charge-weighted rankings retrospectively.

    Rankings may be compared on holdout labels for diagnostics ONLY: do not
    select their policy based on holdout performance. Revenue capture here
    means observed monthly charges of records labeled as churned, not money
    recovered or prospective CLV.
    """
    original = load_data(source)
    validate_source(original)
    scored = pd.read_csv(predictions)
    if not {"customerID", "churn_probability"}.issubset(scored.columns):
        raise ValueError("Predictions must have customerID and churn_probability")
    if len(scored) == 0 or not scored.customerID.is_unique:
        raise ValueError("Prediction keys must be non-empty and unique")
    if not scored.churn_probability.between(0, 1).all():
        raise ValueError("Invalid prediction probability")
    lookup = original.set_index("customerID")
    if not scored.customerID.isin(lookup.index).all():
        raise ValueError("Unknown customer ID in prediction export")
    if len(scored) >= len(original):
        raise ValueError("Portfolio evaluation must use the holdout, not the full source")
    aligned = lookup.loc[scored.customerID, ["Churn", "MonthlyCharges"]].reset_index(drop=True)
    portfolio = scored[["customerID", "churn_probability"]].reset_index(drop=True).copy()
    portfolio["observed_churn"] = aligned["Churn"].astype(int)
    portfolio["monthly_charges"] = aligned["MonthlyCharges"].astype(float)
    # This is a *priority index* using uncalibrated model scores, not E[loss].
    portfolio["charge_weighted_priority"] = (
        portfolio["churn_probability"] * portfolio["monthly_charges"]
    )
    ranked = {
        "risk": portfolio.sort_values(
            ["churn_probability", "customerID"],
            ascending=[False, True], kind="stable"
        ),
        "risk_times_monthly_charge": portfolio.sort_values(
            ["charge_weighted_priority", "customerID"],
            ascending=[False, True], kind="stable"
        ),
    }
    capacities = {}
    for fraction in fractions:
        if not 0 < fraction <= 1:
            raise ValueError("Capacity fractions must be in (0,1]")
        limit = max(1, int(np.ceil(len(portfolio) * fraction)))
        policy = {}
        for name, ordered in ranked.items():
            targeted = ordered.head(limit)
            churned = targeted.loc[targeted.observed_churn.eq(1)]
            policy[name] = {
                "targeted_customers": int(len(targeted)),
                "observed_churners": int(churned.shape[0]),
                "observed_churn_precision": float(churned.shape[0] / len(targeted)),
                "observed_churn_recall": float(
                    churned.shape[0] / portfolio.observed_churn.sum()
                ),
                "targeted_monthly_charge_sum": float(targeted.monthly_charges.sum()),
                "observed_churn_monthly_charge_sum": float(
                    churned.monthly_charges.sum()
                ),
            }
        capacities[str(int(round(fraction * 100)))] = policy

    by_contract = {
        str(name): _summary(group)
        for name, group in original.groupby("Contract", observed=True)
    }
    source_with_tenure = original.copy()
    source_with_tenure["tenure_band"] = pd.cut(
        source_with_tenure.tenure,
        [-0.001, 6, 24, np.inf], labels=["New (0-6)", "Mid (7-24)", "Loyal (25+)"]
    )
    by_tenure = {
        str(name): _summary(group)
        for name, group in source_with_tenure.groupby("tenure_band", observed=True)
    }
    return {
        "methodology": {
            "source": "IBM Telco cross-sectional customer snapshot",
            "ranking_scope": "untouched holdout only; retrospective descriptive comparisons",
            "policy_selection_based_on_holdout": False,
            "value_proxy": "MonthlyCharges * tenure: retrospective historical proxy, NOT CLV",
            "priority_index": "churn_probability * MonthlyCharges; uncalibrated, NOT expected loss",
            "limitations": "No churn event times, treatment data, cohort histories, or causal savings estimates.",
        },
        "source_customers": int(len(original)),
        "holdout_customers": int(len(portfolio)),
        "holdout_observed_churners": int(portfolio.observed_churn.sum()),
        "holdout_observed_churn_monthly_charges": float(
            portfolio.loc[portfolio.observed_churn.eq(1), "monthly_charges"].sum()
        ),
        "by_contract": by_contract,
        "by_tenure": by_tenure,
        "top_k": capacities,
    }


def main():
    parser = argparse.ArgumentParser(description="Cross-sectional churn-value diagnostics")
    parser.add_argument("--data", default=str(SOURCE))
    parser.add_argument("--predictions", default="retention_targeting.csv")
    parser.add_argument("--output", default="value_results.json")
    args = parser.parse_args()
    result = analyze_value(args.data, args.predictions)
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
