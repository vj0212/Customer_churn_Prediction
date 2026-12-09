# One coherent problem: an auditable customer retention decision system

## Executive problem statement

**Given a company's available telecom customer snapshot, estimate which
customers resemble past churn cases, explain the fitted risk scores, and
produce a reproducible, capacity-constrained list for retention review.**

The decision maker has limited contacts per campaign. The product must help
an analyst identify whom to review and what model signals to investigate;
the output is a *prioritized hypothesis for outreach*, not proof that outreach
will change any customer's outcome.

## Data and decision contract

- **Observed input:** 7,043 IBM Telco customer records; cross-sectional
  demographics, subscription/services, tenure and charge snapshot.
- **Observed label:** binary `Churn`. There is no individual cancellation
  timestamp or intervention assignment.
- **Development/holdout:** fixed stratified 80/20 split, random seed 42.
  Development cross-validation chooses the classifier and a separate
  development OOF analysis chooses the F2 sensitivity threshold.
- **Decision unit:** customer. API batch score and deterministic top-capacity
  selection; support both risk and risk × monthly-charge priority *indices*.
- **Explanation:** exact log-odds decomposition of the selected fitted
  Logistic Regression, matching its preprocessing and coefficients. This is
  a diagnostic of the trained model, not a claim about controllable causes.
- **Outcome evidence:** holdout average precision, precision, recall,
  top-K ranking, numeric lineage and figures. No realized retention savings.

## How each batch serves this single workflow

| Batch | Operational question | Evidence |
|---|---|---|
| 1–2 | Can we trust data, leakage prevention and an exact model baseline? | Regression fixture, reproducible split, CI |
| 3 | Which contact threshold trades precision for recall? | Development-only F2 threshold, holdout ranking diagnostics |
| 4 | Can a customer snapshot be validated and represented relationally? | SQLite snapshot mart with SQL/Python feature parity |
| 5 | Can a decision be traced to source bytes, pipeline and code? | MLflow run, hash-tagged artifacts, reports |
| 6 | Can an application score and prioritize limited batches? | FastAPI validated scoring, exact prediction parity |
| 7 | Does capacity change coverage of churn and associated charges? | Cross-sectional capacity comparisons, eight real-data SVGs |
| 8 | Can an analyst inspect exactly why the fitted model assigned this risk? | Additive log-odds explanations, anonymized local chart, exact score reconstruction |
| 9 | Can operations detect issues and reject mismatched scoring artifacts? | Shared strict source contracts, subgroup input monitoring, SHA-256 model integrity plus independent golden-score and holdout metric verification |
| 10 | Can another engineer reproduce and understand the whole solution? | Final integrated README and reproducibility audit |

## What the dataset cannot validate

*No* longitudinal survival curve, survival-time prediction, causal churn
uplift, optimized retention-offer effects, true forward-looking CLV, or
actual recovered revenue can be identified from the supplied customer
snapshot. Historical `MonthlyCharges * tenure` is a proxy, not CLV.
`churn_probability * MonthlyCharges` is a **priority index**, not
calibrated expected loss or monetary value of treatment.

Potentially sensitive demographics (including gender and senior-citizen
status) are present. Their model associations are never grounds for
discriminatory interventions; later governance work should audit subgroup
quality and the chosen operational eligibility rules.

A genuine outreach optimization phase requires (1) pre-contact snapshots,
(2) observable treatment assignments/offer histories, (3) a specified
retention outcome horizon and (4) preferably randomized campaign
experiments. Those are future data requirements, not invented features.

## Extended retention-decision layers (separate evidence regimes)

Level 1 uses transparent **non-demographic** action eligibility hypotheses; Level 2 computes
assumption-based campaign margin/cost scenarios versus no contact, with a
capacity constraint. Level 3 is an **independent synthetic randomized trial**
training a T-learner and evaluating predicted individual uplift against the
simulator's known potential-outcome probabilities. The Telco dataset contains
no observed interventions, so its churn-risk scores must never be represented
as proof of offer effectiveness. The complete verified numerical reports and
SVG visualizations belong under `docs/economics/` and `docs/uplift/` after CI.
