# Retention decisions: action rules, scenario economics, synthetic causal demo

The repository contains **three distinct levels** with **different evidence
standards**. They share a single business goal (capacity-aware retention triage)
but **do not** share invented treatment labels.

## Run everything from a freshly cloned local repository

Use Python 3.11, from the repository root:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
python -m pip install -r requirements.txt
churn-project
```

`churn-project` runs the SQL feature mart, original frozen model, reports,
explanations, monitoring, local release gate, scenario economics and synthetic
trial in their dependency order. If an existing verified model exists,
`churn-project --skip-training` can reuse it. `churn-project --dry-run`
prints commands without requiring model artifacts. The optional MLflow
runtime remains isolated via `requirements-tracking.txt`.

Alternatively run `churn-train`, `churn-economics`, and
`churn-uplift-demo` separately. The uplift demo does not need the
Telco dataset; the economic scenario needs `retention_targeting.csv`
from model training.

## Level 1 — Offer suggestions

Uses contract, tenure, and service configuration only. Suggests onboarding,
service review, voluntary plan review or general customer care; every
candidate is compared against **no contact**. The rule is a possible action,
not a learned treatment recommendation or validated business policy.

## Level 2 — Economic scenario optimization

The model estimates *hypothetical incremental contribution relative to
no contact* as:

`predicted_churn_score × assumed_fraction_of_churn_prevented ×
MonthlyCharges × assumed_contribution_margin × assumed_extra_months
− contact_cost − offer_cost`

In particular, the discount/offer cost applies to everyone contacted,
including people who would have stayed regardless. Capacity policies
compare positive-net candidates prioritized by (a) assumed net value,
(b) predicted churn risk, and (c) risk × monthly charge. The engine can
choose no contact. Break-even analysis and seeded Monte Carlo sensitivity
indicate which input assumptions affect conclusions, not statistical
confidence intervals derived from observed A/B tests.

The local `generated/economics/customer_action_scenarios.csv` includes
customer IDs and is gitignored. Only aggregate reports and SVG plots are
checked into `docs/economics/`, with identical artifacts regenerated in CI.

The companion API `POST /retention/plan` accepts the same validated Batch
as `POST /predict/batch`. It returns the top positive-net hypothetical
action and a capacity-constrained contact flag for each customer, with
the assumptions and an explicit disclaimer. It does not expose outcomes
or discriminate using demographic attributes.

## Level 3 — Synthetic randomized causal experiment

A **separate** reproducible generator creates randomized treatment assignment,
binary observed churn, and heterogeneous simulated treatment effects.
A genuine T-learner trains two scikit-learn outcome models using only
training data and pre-treatment covariates. The unseen holdout is audited
using randomized average treatment effect, true simulated individual
effects, predictive uplift deciles and oracle policy value. The oracle
effects exist only inside this **simulation**.

A deployed causal model needs a real experiment's pre-contact snapshot,
assigned action/propensity, fixed-horizon churn outcome, and intervention
costs. **No trained synthetic uplift model is transferred to Telco users.**
Neither financial scenario nor synthetic treatment estimate is real ROI.

## Reproducibility guardrails

The existing holdout classification metrics, frozen release benchmark,
SQL-quality checks, 12 original SVG figures, model explanations and API
endpoints remain unchanged. CI separately checks mathematical scenario
identities, holdout label independence, randomized-arm support, and
chart provenance.
