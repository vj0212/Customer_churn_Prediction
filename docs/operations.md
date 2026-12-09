# Batch 9: monitoring and model artifact integrity

A local `churn-monitor` command makes **cross-sectional** input distribution
checks and subgroup holdout diagnostics; `churn-release` checks the fixed
regression benchmark and creates an integrity manifest. The model has not
been retrained, and its performance baseline has not changed.

## Startup policy

```bash
churn-train
churn-monitor
churn-release
uvicorn churn_platform.api:app --host 127.0.0.1 --port 8000
```

Before *any* `joblib.load`, API startup calls `verify_release` to check
the exact model, decision JSON and evaluation JSON by SHA-256 and check
existing regression metrics and selected development threshold. Missing or
mismatched artifacts **fail closed** (no scoring API startup). The generated
`release_manifest.json` is local and ignored by Git.

This does not authenticate a publisher: an adversary who can replace both
the files and the manifest could bypass this mechanism. Joblib must only
ever be deserialized from a trusted local source. There is no TLS,
authentication, persistent request logging, model registry, remotely signed
attestation, automated retraining or claim of production readiness.

## Monitoring interpretation

The default reference is the modelling development subset (5,634 records),
compared with the stratified holdout (1,409 records) of the **same snapshot**.
It cannot establish changes over time. The numeric PSI and categorical TVD
are review heuristics, not statistically validated drift alarms.

For new data, use `churn-monitor --candidate path/to/unlabeled.csv`; this
requires the monitoring fields and customer IDs but does NOT accept
a `Churn` label, and does not produce subgroup classification performance.
The candidate is compared against the original development distribution.
The tool does not retain raw candidate rows or emit customer-level identifiers.

Protected/sensitive subgroup summaries are *aggregated* and evaluated only
on holdout with support limits (minimum 50 observations and 20 observed
churners). Observed disparities are a prompt for a governance investigation,
not proof of unfair treatment or suitability for demographic targeting.

The reproducible numerical report and its two SVG images are published under
`docs/monitoring/`, with machine-readable metrics under
`docs/monitoring/summary.json`. The last batch will reconcile all release,
monitoring and visual commands in the final README.


## Engineering hardening (pre-final documentation)

Both CSV training and SQLite mart construction now validate customer records
against the same strict `churn_platform.contracts.Customer` schema used by
the API. External monitoring accepts only validated, unlabeled monitoring
features; unknown categories, negative/nonfinite charges, malformed tenure,
and duplicate customer IDs are rejected. Direct file-based inference uses the
local release-integrity gate; supplying an in-memory fitted estimator remains
a trusted internal use-case. Additional model-to-score reference verification
will be used to establish that a release's model actually produces the
reviewed predictions, independently of its self-issued SHA-256 manifest.


## Independent verified model-to-report identity

A local manifest is not trusted merely because its SHA-256 hashes match.
The `churn-release` command now also loads the trusted fitted model, verifies
its fixed input-row prediction fingerprint against the immutable
`tests/fixtures/release_reference.json`, and **recomputes all existing
holdout classification metrics** against the recorded evaluation. The
frozen source SHA-256 is also checked. The API repeats the score/metric
comparison after loading the pre-hash-verified local joblib model and before
exposing endpoints. A different Logistic Regression estimator with merely
regenerated artifact hashes must be rejected. This is a repeatability
challenge, **not** a cryptographic signature or proof that arbitrary pickle
files are safe. The immutable fixture contains only source row indices and
model scores, not personal identifiers or actual input records.
