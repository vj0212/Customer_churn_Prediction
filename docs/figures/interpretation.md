# Interpretable churn and retention graphics

All eight SVGs are produced by `python -m churn_platform.reporting`
from the real dataset and the frozen validated model outputs, with no chart-only
fictitious metrics. `metrics.json` contains the full numerical provenance.

## Customer snapshot context

![Contract churn](contract_churn.svg)

**Contract:** month-to-month customers show 42.7%
observed churn (1,655/3,875);
two-year customers show 2.8%
(48/1,695).
These are associations, not causal effects of changing contracts.

![Tenure churn](tenure_churn.svg)

**Tenure:** New (0–6 months) is 52.9%;
Loyal (25+) is 14.0%.
This is NOT a Kaplan–Meier survival curve: cancellation times and cohorts
are unavailable.

## Models and retention performance (held-out records)

![Cross validation](cross_validation.svg)

**Model selection:** LogisticRegression achieved
0.6730 development CV Average Precision.
These are five-fold scores, not holdout results.

![Precision recall](precision_recall.svg)

**Held-out ranking:** Average Precision
0.6652; baseline
prevalence 26.5% (374/1,409).

![Retention policy](retention_policy.svg)

**Policy:** default threshold 0.50 targeted 298
customers with recall 53.2%, precision 66.8%.
The development-selected threshold 0.1555 targeted
744, with recall 89.3% and
precision 44.9%. F2 threshold tuning used development
out-of-fold predictions, never these holdout labels.

![Top-k lift](top_k_lift.svg)

**Campaign capacity:** at top 10%, lift is 2.94×,
with 110
observed churners among 141 contacts.
Lift is measured against the holdout churn prevalence, not ROI.

![Reliability](score_reliability.svg)

**Score quality:** held-out Brier score
0.1348.
The plot diagnoses probability reliability; no calibration was fitted.

## Customer-value prioritization (new Batch 7)

![Value prioritization](value_prioritization.svg)

**10% campaign capacity:** risk-only prioritization contacts
141 and captures 110 historically
churned customers (monthly-charge sum 8,656.05);
risk × MonthlyCharges contacts 141 and captures
103 (monthly-charge sum
8,892.50).

These are **retrospective descriptive comparisons on the untouched holdout**.
The policies were defined in advance, not selected for deployment based on
which won on test labels. The charge-weighted score is NOT calibrated
expected loss, CLV, or causal retention uplift. The dataset has one customer
snapshot, not cancellation timestamps, interventions, or monthly ledgers.

## Rebuild locally

```bash
churn-train
python -m churn_platform.value
python -m churn_platform.reporting --output generated/figures
```

The generated SVGs and numeric metadata are also published as CI artifacts.
The figures checked into `docs/figures/` are validated against the generated
source-of-truth images in CI.
