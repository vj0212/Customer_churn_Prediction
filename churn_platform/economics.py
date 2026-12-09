"""Levels 1–2: transparent retention suggestions and assumption-only economics.

Telco has no campaign assignments or outcomes. No actual profit, CLV,
recovered customers, or offer effectiveness can be inferred from this data.
"""
import argparse
import json
import math
from dataclasses import dataclass, asdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from churn_platform.data import load_data
from churn_platform.mart import SOURCE

# Illustrative inputs only; not learned effects or observed company costs.
ACTIONS = {
    "onboarding": {"effect": .12, "contact": 5., "offer": 6.,
                   "why": "Tenure up to six months: offer setup and bill explanation."},
    "service_review": {"effect": .18, "contact": 5., "offer": 12.,
                       "why": "Fiber customer without technical support: service review."},
    "plan_review": {"effect": .20, "contact": 5., "offer": 18.,
                    "why": "Month-to-month customer: optional contract-plan review."},
    "care_check": {"effect": .08, "contact": 5., "offer": 8.,
                   "why": "General customer-care review."},
}


@dataclass(frozen=True)
class Assumptions:
    margin: float = .60
    months: int = 6
    effect_multiplier: float = 1.
    draws: int = 1000
    seed: int = 42

    def __post_init__(self):
        if not math.isfinite(self.margin) or not 0 < self.margin <= 1:
            raise ValueError("Margin must be (0,1]")
        if not isinstance(self.months, int) or self.months < 1:
            raise ValueError("Months must be a positive integer")
        if not math.isfinite(self.effect_multiplier) or not 0 <= self.effect_multiplier <= 3:
            raise ValueError("Effect multiplier must be [0,3]")
        if not isinstance(self.draws, int) or self.draws < 100:
            raise ValueError("At least 100 Monte Carlo scenarios required")


def eligible_actions(row):
    """Do not choose offers by protected/demographic attributes."""
    actions = ["care_check"]
    if int(row["tenure"]) <= 6:
        actions.append("onboarding")
    if str(row["InternetService"]) == "Fiber optic" and str(row["TechSupport"]) == "No":
        actions.append("service_review")
    if str(row["Contract"]) == "Month-to-month":
        actions.append("plan_review")
    return actions


def action_candidates(row, assumptions=Assumptions()):
    p, monthly = float(row["churn_probability"]), float(row["MonthlyCharges"])
    if not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("Invalid churn probability")
    if not math.isfinite(monthly) or monthly < 0:
        raise ValueError("Invalid monthly charge")
    base = p * monthly * assumptions.margin * assumptions.months
    possibilities = []
    for action in eligible_actions(row):
        spec = ACTIONS[action]
        effect = min(1., spec["effect"] * assumptions.effect_multiplier)
        cost = spec["contact"] + spec["offer"]
        possibilities.append({
            "action": action, "reason": spec["why"], "assumed_effect": effect,
            "modeled_gross": base * effect, "modeled_cost": cost,
            "modeled_net": base * effect - cost,
            "break_even_effect": cost / base if base > 0 else None,
        })
    possibilities.append({
        "action": "no_contact", "reason": "No positive-value action under assumptions",
        "assumed_effect": 0., "modeled_gross": 0.,
        "modeled_cost": 0., "modeled_net": 0., "break_even_effect": 0.,
    })
    return sorted(possibilities, key=lambda x: (-x["modeled_net"], x["action"]))


def plan_portfolio(raw, scores, assumptions=Assumptions()):
    """Operate only on input features and scores, never historical Churn labels."""
    if (not {"customerID", "churn_probability"}.issubset(scores.columns)
            or scores.empty or not scores.customerID.is_unique
            or not raw.customerID.is_unique
            or not scores.customerID.isin(raw.customerID).all()
            or not scores.churn_probability.between(0, 1).all()):
        raise ValueError("Invalid, duplicated, or unaligned scoring population")
    aligned = raw.drop(columns=["Churn"], errors="ignore").set_index("customerID").loc[
        scores.customerID].reset_index()
    aligned["churn_probability"] = scores.churn_probability.to_numpy(dtype=float)
    records = []
    for customer in aligned.to_dict("records"):
        best = action_candidates(customer, assumptions)[0]
        records.append({
            "customerID": str(customer["customerID"]),
            "churn_probability": float(customer["churn_probability"]),
            "MonthlyCharges": float(customer["MonthlyCharges"]),
            "Contract": str(customer["Contract"]),
            "tenure": int(customer["tenure"]),
            **best,
        })
    return pd.DataFrame(records)


def choose_contacts(portfolio, capacity, policy="net_benefit"):
    if not isinstance(capacity, int) or capacity < 0:
        raise ValueError("Contact capacity must be a non-negative integer")
    sort_key = {
        "net_benefit": "modeled_net",
        "risk_only": "churn_probability",
        "risk_times_charges": "risk_times_charges",
    }.get(policy)
    if sort_key is None:
        raise ValueError("Unknown policy")
    allowed = portfolio.loc[(portfolio.action != "no_contact") &
                             (portfolio.modeled_net > 0)].copy()
    allowed["risk_times_charges"] = allowed.churn_probability * allowed.MonthlyCharges
    return allowed.sort_values([sort_key, "customerID"],
                               ascending=[False, True], kind="stable").head(
        capacity).drop(columns=["risk_times_charges"])


def capacity_results(portfolio, assumptions=Assumptions(),
                     fractions=(0, .05, .10, .20, .30, .50, 1.)):
    output = []
    for fraction in fractions:
        if not 0 <= fraction <= 1:
            raise ValueError("Fractions must be in [0,1]")
        capacity = int(math.ceil(len(portfolio) * fraction))
        for policy in ("net_benefit", "risk_only", "risk_times_charges"):
            chosen = choose_contacts(portfolio, capacity, policy)
            gross, cost = float(chosen.modeled_gross.sum()), float(chosen.modeled_cost.sum())
            unscaled = float((chosen.churn_probability * chosen.MonthlyCharges).sum())
            denom = unscaled * assumptions.margin * assumptions.months
            output.append({
                "policy": policy, "capacity_fraction": float(fraction),
                "capacity": capacity, "contacts": int(len(chosen)),
                "modeled_gross": gross, "modeled_cost": cost,
                "modeled_net": gross - cost,
                "common_effect_break_even": cost / denom if denom > 0 else None,
            })
    return pd.DataFrame(output)


def monte_carlo(chosen, assumptions=Assumptions()):
    """Common efficacy uncertainty: scenario quantiles, NOT statistical confidence."""
    if chosen.empty:
        return {"p05": 0., "median": 0., "p95": 0., "probability_loss": 0.}
    base = chosen.churn_probability.to_numpy(float) * chosen.MonthlyCharges.to_numpy(float)
    base *= assumptions.margin * assumptions.months
    effect = chosen.assumed_effect.to_numpy(float)
    factor = np.random.default_rng(assumptions.seed).triangular(.2, 1., 1.8, assumptions.draws)
    samples = np.minimum(1, effect[None, :] * factor[:, None]) @ base - chosen.modeled_cost.sum()
    return {
        "p05": float(np.quantile(samples, .05)),
        "median": float(np.quantile(samples, .5)),
        "p95": float(np.quantile(samples, .95)),
        "probability_loss": float(np.mean(samples < 0)),
    }


def make_report(source=SOURCE, predictions="retention_targeting.csv",
                output="generated/economics", assumptions=Assumptions()):
    portfolio = plan_portfolio(load_data(source), pd.read_csv(predictions), assumptions)
    dest = Path(output)
    dest.mkdir(parents=True, exist_ok=True)
    # Customer-level artifact is local and gitignored. Never publish in docs/.
    portfolio.to_csv(dest / "customer_action_scenarios.csv", index=False)
    curve = capacity_results(portfolio, assumptions)
    count = len(portfolio)
    selected = choose_contacts(portfolio, math.ceil(count * .10))
    uncertain = monte_carlo(selected, assumptions)
    action_counts = {str(k): int(v) for k, v in portfolio.action.value_counts().items()}
    # A group-level offer/no-offer scenario. No actual treatment or Churn label.
    tenure_labels = ["New (0–6)", "Mid (7–24)", "Established (25+)"]
    portfolio["tenure_group"] = pd.cut(
        portfolio.tenure, bins=[-1, 6, 24, 72],
        labels=tenure_labels
    )
    segments = {
        str(contract) + " | " + str(band): {
            "customers": int(len(sub)),
            "hypothetical_contacts": int((sub.action != "no_contact").sum()),
            "modeled_net_if_all_positive_offers": float(sub.modeled_net.sum()),
            "no_contact_baseline_increment": 0.,
        }
        for (contract, band), sub in portfolio.groupby(
            ["Contract", "tenure_group"], observed=True
        )
    }
    top = curve.loc[(curve.policy == "net_benefit") &
                    (curve.capacity_fraction == .10)].iloc[0].to_dict()
    # pandas casts missing break-even figures (zero-contact scenarios) to NaN;
    # serialize them explicitly as JSON null, never non-standard NaN.
    json_rows = [
        {k: (None if pd.isna(v) else v) for k, v in row.items()}
        for row in curve.to_dict("records")
    ]
    report = {
        "source": "Real static Telco HOLDOUT features and model scores, no intervention labels",
        "financial_evidence": "Entirely hypothetical scenarios, not observed profits or actual causal uplift",
        "observed_churn_used_for_decisions": False,
        "population": count,
        "assumptions": asdict(assumptions),
        "action_library": ACTIONS,
        "action_counts": action_counts,
        "segment_scenarios": segments,
        "capacity_policies": json_rows,
        "top_10_percent": top,
        "top_10_percent_scenario_interval": uncertain,
        "limitations": [
            "Treatment effects and offer costs are assumed, never fitted from Telco.",
            "Churn risk scores are not independently calibrated financial probabilities.",
            "No-contact incremental contribution is zero, not company revenue.",
            "Scenario quantiles are not confidence intervals for actual treatment effects.",
        ],
    }
    (dest / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "economics-v1",
                         "font.family": "DejaVu Sans",
                         "axes.spines.right": False, "axes.spines.top": False})
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for name, label, color in [
        ("net_benefit", "Scenario net priority", "#36876e"),
        ("risk_only", "Risk", "#42799b"),
        ("risk_times_charges", "Risk × charges", "#c18d4b"),
    ]:
        subset = curve.loc[curve.policy == name]
        ax.plot(subset.capacity_fraction * 100, subset.modeled_net, "o-",
                label=label, color=color, linewidth=2)
    ax.axhline(0, linestyle="--", color="#555", label="No contact")
    ax.set(xlabel="Contact capacity (% of held-out customers)",
           ylabel="Assumed incremental contribution ($)",
           title="Hypothetical retained margin minus costs — NOT actual ROI")
    ax.legend()
    fig.tight_layout()
    fig.savefig(dest / "profit_vs_capacity.svg", metadata={"Date": None})
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    grid = np.linspace(0, .6, 61)
    total_base = float((selected.churn_probability * selected.MonthlyCharges).sum())
    possible = grid * total_base * assumptions.margin * assumptions.months
    ax.plot(grid*100, possible - selected.modeled_cost.sum(), color="#42799b")
    ax.axhline(0, color="#555", linestyle="--")
    ax.set(xlabel="Common preventable share of churn risk (%)",
           ylabel="Hypothetical incremental contribution ($)",
           title="Top 10% selected customers: break-even scenario")
    fig.tight_layout()
    fig.savefig(dest / "break_even.svg", metadata={"Date": None})
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8.5, 4.7))
    keys = list(ACTIONS) + ["no_contact"]
    ax.barh(keys, [action_counts.get(k, 0) for k in keys], color="#4a8b91")
    ax.set(xlabel="Holdout customers", title="Rules-based action proposals (hypotheses)")
    fig.tight_layout()
    fig.savefig(dest / "action_mix.svg", metadata={"Date": None})
    plt.close(fig)
    md = f"""# Retention scenario decision layer — not observed campaign profit

These graphics use {count:,} real Telco holdout **scores and features** but
**no observed interventions or intervention outcomes**. Action-specific
preventable fractions, costs, contribution margin ({assumptions.margin:.0%})
and added tenure ({assumptions.months} months) are hypothetical inputs.

## Level 1: eligible intervention hypotheses

![Proposed action mix](action_mix.svg)

The engine proposes onboarding, service checks, voluntary plan reviews,
or general care from **service, tenure and contract** conditions. It
always compares each option to no contact (zero incremental action profit).
No demographic attributes determine eligibility. Simulated chosen actions:
`{json.dumps(action_counts, sort_keys=True)}`.

## Level 2: scenario-based financial decision

![Scenario contribution by capacity](profit_vs_capacity.svg)

For 10% budget, modeled net-priority contacts **{top['contacts']}**
accounts. Hypothetical gross incremental margin **{top['modeled_gross']:,.2f}**
minus costs **{top['modeled_cost']:,.2f}** gives modeled net
**{top['modeled_net']:,.2f}**. These values are *not* revenue recovered.

![Break-even efficacy](break_even.svg)

For the same selected contacts, a common assumed preventable fraction
must be **{top['common_effect_break_even']:.2%}** to cover contact/offer costs.
A shared triangular efficacy-uncertainty scenario yields 5–95% interval
**{uncertain['p05']:,.2f} to {uncertain['p95']:,.2f}** and
**{uncertain['probability_loss']:.1%}** of simulations below zero.
These are sensitivity scenarios, not statistical confidence intervals.

## Segment-level retain versus no-contact scenarios

![Contract and tenure group scenarios](segment_scenarios.svg)

Each cell shows the **sum of assumed positive-net actions** in a contract
and tenure group, compared with not contacting that group (incremental net 0).
This view has **no global contact-capacity constraint** and does not indicate
the probability an actual retention program would succeed. Group sample sizes
are shown within the cells.

![Uncertain efficacy interval](scenario_uncertainty.svg)

The range describes the hypothetical shared multiplier on assumed
effectiveness. It is **not** an observed effect confidence interval.

## Level 3: simulated randomized trial

`churn-uplift-demo` independently demonstrates T-learning on a synthetic
randomized experiment with simulated potential outcomes. It never
pretends that IBM Telco has treatment assignments or validated offer effects.

## Local commands

```bash
python -m pip install -r requirements.txt
churn-train
churn-economics
churn-uplift-demo
```

All outputs (including a local customer-level CSV) are in
`generated/economics/`. Raw customer IDs are **never** committed into the
versioned figures or numerical summary.
"""
    # Contract × tenure: positive-value offers compared to no contact by
    # segment (unconstrained contact capacity; illustrative only).
    contracts = ["Month-to-month", "One year", "Two year"]
    fig, ax = plt.subplots(figsize=(10, 5.4))
    matrix = np.array([
        [segments.get(contract + " | " + band,
                      {"modeled_net_if_all_positive_offers": 0.})[
                          "modeled_net_if_all_positive_offers"]
         for band in tenure_labels]
        for contract in contracts
    ], dtype=float)
    im = ax.imshow(matrix, cmap="YlGn", aspect="auto", vmin=0)
    ax.set_xticks(range(len(tenure_labels)), tenure_labels)
    ax.set_yticks(range(len(contracts)), contracts)
    for i, contract in enumerate(contracts):
        for j, band in enumerate(tenure_labels):
            group = segments.get(contract + " | " + band, {})
            ax.text(j, i,
                    f"{matrix[i,j]:,.0f}\\n(n={group.get('customers', 0)})",
                    ha="center", va="center", fontsize=9)
    ax.set_title("Contract × tenure: assumed net vs no contact (NOT observed profit)")
    fig.colorbar(im, ax=ax, label="Hypothetical net contribution ($)")
    fig.tight_layout()
    fig.savefig(dest / "segment_scenarios.svg", metadata={"Date": None})
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.8, 3.7))
    ax.errorbar(
        uncertain["median"], [0],
        xerr=[[uncertain["median"] - uncertain["p05"]],
              [uncertain["p95"] - uncertain["median"]]],
        fmt="o", capsize=8, linewidth=3, color="#477da1",
        label="Assumed efficacy uncertainty 5–95%"
    )
    ax.axvline(0, color="#555", linestyle="--", label="No contact")
    ax.set(yticks=[0], yticklabels=["Top 10% allocation"],
           xlabel="Hypothetical net contribution ($)",
           title="Scenario uncertainty (NOT observed confidence interval)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(dest / "scenario_uncertainty.svg", metadata={"Date": None})
    plt.close(fig)

    (dest / "interpretation.md").write_text(md)
    return report


def main():
    ap = argparse.ArgumentParser(description="Three-level retention economics: offer rules and scenario profit")
    ap.add_argument("--data", default=str(SOURCE))
    ap.add_argument("--predictions", default="retention_targeting.csv")
    ap.add_argument("--output", default="generated/economics")
    ap.add_argument("--margin", type=float, default=.60)
    ap.add_argument("--months", type=int, default=6)
    ap.add_argument("--effect-multiplier", type=float, default=1.)
    args = ap.parse_args()
    result = make_report(args.data, args.predictions, args.output,
                         Assumptions(args.margin, args.months, args.effect_multiplier))
    print(json.dumps({"population": result["population"], "top_10_percent": result["top_10_percent"],
                      "uncertainty": result["top_10_percent_scenario_interval"]}, indent=2))


if __name__ == "__main__":
    main()
