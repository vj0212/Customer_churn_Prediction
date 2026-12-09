# Static customer mart: data contract

This batch adds a real SQL transformation pipeline for the source IBM Telco
Customer Churn CSV while keeping the original supervised pipeline unchanged.

## Source and grain

The 7,043-row CSV contains **one cross-sectional record per customer**.
There is no event timestamp, transaction history, billing ledger, treatment
assignment, or longitudinal observation window. Therefore, the SQLite tables
named `billing_snapshot` and `services_snapshot` are **not** real event streams.
The database is reproducible and ephemeral. We do not pretend to backfill
monthly transactions or forecast a time horizon from this dataset.

## Data flow

```text
Source CSV (one row / customer)
   | pandas schema and business-rule validation
   v
SQLite transaction (four relational snapshot tables)
   | SQL foreign keys and grain assertions
   v
SQL customer_features view query
   | source-to-mart reconciliation
   v
Customer feature mart CSV + quality report JSON
```

The mart exports `churn` as an evaluation **label**, not a model feature.
The existing ML pipeline trains directly on the original CSV and excludes
`Churn` and `customerID`, preserving the historical holdout benchmark.

## Feature semantics

- `historical_revenue_proxy`: `monthly_charges * tenure_months`; this is not predictive CLV.
- `service_count`: nine distinct offered services including internet service.
- `spending_ratio`: `monthly_charges * tenure / total_charges` when defined.
- `tenure_segment`: New <= 6, Mid <= 24, Loyal > 24 months.
- `month_to_month`: contract-type indicator, **not** an observed monthly event.
- `total_charges_zero_tenure_adjusted`: blank charges at zero tenure become zero.
- `churn`: historical label, intentionally excluded from the supervised feature mart inputs.

## Validation boundaries

Tests enforce exact customer grain, no duplicate IDs, source label preservation,
basic source-domain validity, SQL-vs-Python feature parity, and deterministic
rebuilds. This is a local SQL data-engineering foundation, not yet a production
warehouse, dbt project, temporal feature store or event-ingestion system.

The optional future event simulator must remain explicitly synthetic, with
independent data generated as demonstrations—not relabeled source records.
