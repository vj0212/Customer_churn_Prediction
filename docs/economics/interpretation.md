# Retention scenario decision layer — not observed campaign profit

These graphics use 1,409 real Telco holdout **scores and features** but
**no observed interventions or intervention outcomes**. Action-specific
preventable fractions, costs, contribution margin (60%)
and added tenure (6 months) are hypothetical inputs.

## Level 1: eligible intervention hypotheses

![Proposed action mix](action_mix.svg)

The engine proposes onboarding, service checks, voluntary plan reviews,
or general care from **service, tenure and contract** conditions. It
always compares each option to no contact (zero incremental action profit).
No demographic attributes determine eligibility. Simulated chosen actions:
`{"no_contact": 976, "onboarding": 35, "plan_review": 60, "service_review": 338}`.

## Level 2: scenario-based financial decision

![Scenario contribution by capacity](profit_vs_capacity.svg)

For 10% budget, modeled net-priority contacts **141**
accounts. Hypothetical gross incremental margin **6,128.40**
minus costs **2,517.00** gives modeled net
**3,611.40**. These values are *not* revenue recovered.

![Break-even efficacy](break_even.svg)

For the same selected contacts, a common assumed preventable fraction
must be **7.53%** to cover contact/offer costs.
A shared triangular efficacy-uncertainty scenario yields 5–95% interval
**238.64 to 6,947.96** and
**3.3%** of simulations below zero.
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
