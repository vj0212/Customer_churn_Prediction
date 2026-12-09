# Local retention API

Train first with `churn-train`, then run `uvicorn churn_platform.api:app --host 127.0.0.1 --port 8000`. Open /docs for the raw customer schema. GET /health reports readiness; POST /predict scores one customer; POST /predict/batch scores up to 1000 unique customers and recommends contacts up to the requested capacity, ranked by risk above the development-selected threshold. Ties use customer ID. No causal uplift or savings are claimed. No customer data is persisted by the API. Only load trusted local joblib artifacts; this demonstration has no authentication, TLS, remote deployment or production load test. CI reconciles all holdout predictions against the existing batch output and records in-process request latency in api_validation.json.

## Auditable single-customer explanation

`POST /explain` takes the same validated customer record as `/predict` and
returns **the same risk score** plus additive transformed-feature log-odds
terms from the fitted Logistic Regression. The baseline (intercept), listed
increasing/decreasing terms, and the remaining terms reconstruct the exact
model log-odds. These are neither SHAP values nor causal reasons to change
contract or pricing. The API does not expose actual churn labels or customer
identifiers to the public explanatory SVGs. This is a local demo API; never
expose it publicly without authentication and additional governance.
