# Batch 9 — Monitoring, governance and release integrity

**Purpose:** Identify questionable scoring inputs, publish conservative
subgroup diagnostics and refuse mismatched model artifacts. This supports the
[canonical retention decision problem](../problem_statement.md).

## Input-distribution checks

![Numeric PSI and categorical total variation](input_distributions.svg)

**Scope:** development-versus-holdout split of SAME dataset; not production drift.
Reference rows: **5,634**;
comparison rows: **1,409**.

Computed values: tenure: 0.0066 (PSI), MonthlyCharges: 0.0124 (PSI), Contract: 0.0047 (total_variation), InternetService: 0.0060 (total_variation), PaymentMethod: 0.0079 (total_variation).

PSI uses quantile bins from the reference and pseudocount smoothing; total
variation is half the sum of absolute category-proportion differences.
Heuristic review thresholds: PSI above 0.2, categorical TVD above
0.1. These are *manual investigation prompts*, not statistical drift
proof, production change detection, or automatically selected thresholds.
No review heuristic was exceeded in this snapshot comparison.


## Group-level holdout diagnostics

![Subgroup recall](subgroup_recall.svg)

| Group | Value | n | Observed churners | Recall |
|---|---|---:|---:|---:|
| gender | Female | 687 | 193 | 88.6% |
| gender | Male | 722 | 181 | 90.1% |
| SeniorCitizen | 0 | 1187 | 276 | 86.2% |
| SeniorCitizen | 1 | 222 | 98 | 98.0% |
| Contract | Month-to-month | 773 | 329 | 95.4% |
| Contract | One year | 300 | 36 | 55.6% |
| Contract | Two year | 336 | 9 | suppressed (limited support) |


Metrics use the **fixed 0.8/0.2 stratified split**. No subgroup labels were
used to train, tune, reweight or select the model. Suppress group precision,
recall and Average Precision when fewer than 50 people or
20 observed churners are present. These diagnostics do
not establish equal treatment, causality, or fairness guarantees.

## Release gate

The `churn-release` command creates a local manifest after comparing the
selected estimator, split sizes, holdout metrics and confusion matrix against
the **existing numerical regression fixture**. It binds the three scoring
artifacts (joblib model, evaluation report, decision report) by SHA-256.
The FastAPI lifespan verifies the manifest before unpickling joblib and
refuses missing/tampered/mismatched artifacts. This is a *local integrity and
regression check*, NOT a signed attestation, deployment approval, or
generalization guarantee. Models that differ from the existing validated
benchmark require an explicitly reviewed update to the regression fixture.

No raw customer IDs, personal-level outcomes, model input rows or individual
protected attributes are persisted in monitoring summaries or charts.
Authenticated service access, actual production telemetry, performance
over time and campaign outcomes remain future work.

## Reproduction

```bash
churn-train
churn-monitor
churn-release
python tests/assert_governance.py
```
