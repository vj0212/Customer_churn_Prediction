# Batch 5: local MLOps experiment lineage

Use `churn-train` to generate evaluation and decision JSON, a fitted
`best_churn_model.pkl`, and batch predictions; then execute
`python -m churn_platform.tracking` from the separate tracking environment to create a **local** MLflow experiment and persist the
validated outputs to an SQLite tracking backend and filesystem artifact
store. The tracking operation does **not** refit the classifier or change
model selection, predictions, baseline metrics, or thresholds.

```text
Source CSV ──> sklearn CV, held-out metrics ──> best_churn_model.pkl
   │                    │                         │
   └──────── SHA-256 ───┼── evaluation JSON ──────┤
                        └── retention decisions ──┤
                                                  v
                                     churn-track / MLflow
                                                  │
                        ┌─────────────────────────┴──────────────────┐
                   SQLite metadata                         Local artifacts
                   params, scores, tags                    model, reports,
                   git SHA, dataset hash                    environment file
```

## Guarantees

- Source CSV and persisted model content are independently SHA-256 hashed.
- Git commit, runtime package versions, selected hyperparameters, average
  precision and retention metrics are recorded as MLflow tags/params/metrics.
- The exact existing fitted pipeline is retained as a **joblib artifact**;
  this is not a registered MLflow Model nor a serving endpoint.
- CI reads back the local database, metrics, hashes, and stored artifacts
  and rejects discrepancies with evaluated outputs.
- Project data is a cross-sectional snapshot; do not claim this implements
  continuous deployment, drift detection, automated retraining or model promotion.
- Backend is local SQLite + filesystem, not a remote MLflow Tracking Server.

## Run

```bash
# From the repository root: preserve the validated modelling environment.
python -m pip install -r requirements.txt
churn-build-mart
churn-train

# MLflow 3.6 requires pandas <3; use a separate Python environment.
python -m venv .venv-tracking
.venv-tracking/bin/python -m pip install -r requirements-tracking.txt
.venv-tracking/bin/python -m churn_platform.tracking
.venv-tracking/bin/python tests/assert_tracking.py
```

On Windows, replace `.venv-tracking/bin/python` with
`.venv-tracking\\Scripts\\python.exe`.

The MLflow tracking module is intentionally **not** an entry point in the base
package because its pandas requirement conflicts with the baseline estimator
environment. The original fitted joblib model is tracked as opaque bytes and
is loaded for inference only in the validated modelling environment.

`mlruns_local/` and the generated model are excluded from Git. CI uploads
an audit summary and experiments as a workflow artifact. Do not commit MLflow
metadata containing customer identifiers if adding more logging later.
