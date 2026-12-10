# Customer Churn Intelligence | From Risk Prediction to Retention Decisions

**An end-to-end, locally reproducible Python + SQL + scikit-learn + FastAPI + MLflow portfolio project** that turns a static telecom-customer snapshot into **validated risk scores, explainable customer rankings, budget-aware outreach recommendations, assumption-based financial scenarios, and a separately identified synthetic causal-learning demonstration**.

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue)](pyproject.toml)
[![Project version](https://img.shields.io/badge/version-0.10.0-176b77)](pyproject.toml)
[![CI: validate on pull requests](https://img.shields.io/github/actions/workflow/status/vj0212/Customer_churn_Prediction/validate.yml?branch=main&label=PR%20validation)](.github/workflows/validate.yml)
[![License](https://img.shields.io/badge/license-repository-lightgrey)](LICENSE)

> **Business objective:** Given an available customer snapshot, identify customers whose attributes resemble past churn cases, explain *why the fitted model gives those scores*, and produce a reproducible list of customers to **consider** for retention outreach under a limited contact budget.
>
> **Evidence boundary:** Prediction performance and historical churn associations are measured on real IBM Telco records. Retention-offer effectiveness, contribution margins, offer costs, and scenario profits are **assumptions**, not observed financial returns. The uplift experiment uses **independent synthetic randomized data**, not real Telco offer histories.

**Navigate:** [Results](#1-verified-results-at-a-glance) · [Architecture](#2-system-architecture-and-data-flow) · [Run locally](#3-install-and-reproduce-locally) · [Data engineering](#4-data-contracts-and-sql-feature-mart) · [Model selection](#5-leakage-aware-feature-engineering-and-model-selection) · [Decision policies](#6-risk-thresholds-and-capacity-aware-targeting) · [Value analysis](#7-retrospective-value-coverage-not-revenue-saved) · [Explanations](#8-explainable-churn-risk-scores) · [API](#9-inference-and-retention-api) · [Economics](#10-three-level-retention-decision-intelligence) · [Monitoring](#11-operational-integrity-monitoring-and-governance) · [MLOps](#12-experiment-lineage-ci-and-automated-reproducibility) · [Folder guide](#13-repository-map-and-generated-artifacts) · [CV highlights](#14-cv-and-interview-ready-engineering-highlights) · [Limitations](#15-evidence-boundaries-and-next-real-world-milestone)

---

## 1. Verified results at a glance

All figures below trace to **[the frozen regression fixture](tests/fixtures/batch01_reference.json)**, **[model and targeting gallery data](docs/figures/metrics.json)**, **[economic scenario results](docs/economics/summary.json)**, or **[synthetic trial results](docs/uplift/summary.json)**. The CI workflow checks the saved outputs against fresh executions; amounts tagged *hypothetical* must never be reported as realized financial results.

| Evidence group | Reproducible result | Engineering / business interpretation |
|---|---:|---|
| Data snapshot | **7,043** customers | One customer per record; no event log or historical treatments |
| Fixed stratified split | **5,634 train / 1,409 holdout** | Model selection restricted to development data |
| Selected estimator | **Logistic Regression, C=10** | Highest development five-fold **Average Precision: 0.6730** among tested configurations |
| Holdout classification at 0.50 | **80.55% accuracy; 66.78% precision; 53.21% recall** | Standard default-cutoff evaluation |
| Holdout ranking | **0.6652 Average Precision** | Better suited to ranking an imbalanced churn class than accuracy alone |
| Holdout prevalence | **374 / 1,409 = 26.54%** | Reference level for comparing targeting lift |
| Top-10% risk targeting | **110 historical churners / 141 ranked customers** | **78.01% Precision@K; 2.94× lift** versus holdout prevalence |
| High-recall development threshold | **0.15545** | **89.30% recall**, at **44.89% precision**, over **744** holdout customers |
| Model explanations | **1,409 / 1,409** holdout cases | Additive transformed-feature terms reconstruct the fitted model; saved-score discrepancy **0** |
| Scenario-based outreach | **433 positive-net action suggestions; 976 no-contact suggestions** | *Entirely assumption-dependent*, not causal effectiveness |
| 10%-capacity economic scenario | **$6,128.40 assumed gross − $2,517.00 assumed costs = $3,611.40 modeled net** | **Hypothetical incremental contribution**, **not** earned or saved money |
| Independent synthetic trial | **6,500** simulated people; **4,550/1,950** train/test | A genuine T-learner and randomized evaluation *only on synthetic data* |
| Quality gate | **37 main tests + 3 MLflow tests; 46 passing CI steps** | Validated on Ubuntu / Python 3.11 in the most recent integrated pre-README run |

**Why these metrics?** A retention team makes a *ranking and capacity* decision. Average Precision, Precision@K, lift, and recall describe that better than accuracy in isolation. Financial scenarios instead answer *what would need to be true* for outreach to be worthwhile. Causal uplift requires different data entirely.

> **Before vs Now:** **Before:** a notebook-style churn classification project whose claims and figures were hard to reconcile with a deployable decision. **Now:** a fixed, testable model baseline connected to ranking, application interfaces, governance, and clearly separated hypothetical economics and causal demonstrations.

---

## 2. System architecture and data flow

The design deliberately keeps the **observed-data pipeline**, **assumption-based decision engine**, and **synthetic causal experiment** distinct. They serve one retention-decision goal without pretending that hypothetical interventions are recorded facts.

### 2.1 End-to-end architecture

```mermaid
flowchart TD
    A["IBM Telco snapshot<br/>7,043 customers / churn labels"] --> B["Shared strict customer contract<br/>data.py + contracts.py"]
    B --> C["SQL engineering path<br/>mart.py + sql/*.sql<br/>SQLite in-memory snapshots"]
    C --> D["Validated feature mart CSV<br/>source/SQL reconciliation"]
    B --> E["Supervised modelling path<br/>features.py + modeling.py"]
    E --> F["Stratified 80/20 split<br/>5-fold CV on development only"]
    F --> G["Selected Logistic Regression<br/>trained pipeline + eval JSON"]
    G --> H["Holdout probabilities<br/>retention_targeting.csv"]
    H --> I["Risk and top-K policy<br/>decision.py + value.py"]
    H --> J["Scenario-only economics<br/>economics.py"]
    J --> K["Eligible action / no-contact<br/>capacity and break-even results"]
    G --> L["Exact log-odds decomposition<br/>explanations.py"]
    G --> M["Trusted-local release gate<br/>hashes + golden scores + holdout parity"]
    M --> N["FastAPI<br/>predict / explain / batch / retention plan"]
    H --> O["Static monitoring / subgroup audit<br/>monitoring.py"]
    G --> P["MLflow in isolated environment<br/>tracking.py"]
    Q["Separate synthetic randomized trial<br/>uplift.py: no Telco training labels"] --> R["T-learner + synthetic policy audit"]
    I --> S["Versioned SVGs / JSON / interpretations"]
    J --> S
    L --> S
    O --> S
    R --> S
    D -. "Validated parallel SQL output;<br/>not the fitted model's training input" .-> E
```

**What:** Three deliberately different computation paths: (1) real supervised churn-risk analysis, (2) hypothetical customer action economics, and (3) a synthetic randomized uplift example.

**How:** The same validated source supports a relational mart and model workflow. The trained classifier exports probabilities for retrospective ranking, explanations, API scoring, monitoring, and economic assumptions. Synthetic data are generated and trained in a separate module. Published figures are regenerated and checked in GitHub Actions.

**Why:** This prevents two serious misleading claims: calling a local SQLite snapshot a streaming production warehouse, and claiming that a churn-risk classifier or simulated treatment data prove real retention profit.

**Architecture trade-off:** The SQLite mart is a **validated parallel demonstration**, not the data source consumed by `training.py`; training reads the same strictly validated original CSV to preserve the frozen benchmark. `churn-project` orchestrates both paths, but does not create production event ingestion, a shared online feature store, or automated model retraining.

> **Before vs Now:** **Before:** analysis, training and visual outputs were largely organized around an individual script. **Now:** each stage has a named module, explicit inputs/outputs, a dependency-aware local runner, and tests validating joins, release artifacts, and numerical provenance.

### 2.2 Data and control boundaries

```mermaid
flowchart LR
    X["Observed features + label"] --> Y["Train / rank / evaluate"]
    Y --> Z["Historical evidence<br/>AP, lift, recall, charts"]
    Y --> S["Fitted churn score"]
    S --> F["Offer hypotheses<br/>invented efficacy / cost inputs"]
    F --> G["Hypothetical net contribution<br/>and contact decision"]
    U["Independent simulated<br/>randomized treatment + outcomes"] --> V["T-learner demonstration"]
    V --> W["Synthetic-effect evidence<br/>NOT transferable to Telco"]
```

**Why this boundary matters:** Measured churn risk, assumed preventable risk, and randomized treatment effect are three different quantities. Their reports, charts, and claims must not be conflated.

> **Before vs Now:** **Before:** risk, business value and intervention benefit could appear interchangeable in project narratives. **Now:** the project has explicit code-level and documentation-level boundaries between historical association, scenario assumptions, and synthetic causal learning.

---

## 3. Install and reproduce locally

### 3.1 Clean clone: Python 3.11

**What:** One base environment installs the complete offline modelling, SQL, reporting, API, economics, and synthetic-uplift modules. All main CLI entrypoints are declared in [`pyproject.toml`](pyproject.toml), and [`requirements.txt`](requirements.txt) installs the package in editable mode.

**How (Windows PowerShell):**

```powershell
git clone https://github.com/vj0212/Customer_churn_Prediction.git
cd Customer_churn_Prediction
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
churn-project
```

**How (Linux/macOS):**

```bash
git clone https://github.com/vj0212/Customer_churn_Prediction.git
cd Customer_churn_Prediction
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
churn-project
```

If PowerShell blocks environment activation, the interpreter can be invoked directly with `.\.venv\Scripts\python.exe -m pip ...`; this avoids changing execution-policy settings.

**What `churn-project` executes, in order:** SQL mart → supervised training → descriptive value audit → eight-figure report → model explanations → input monitoring → trusted-local release manifest → assumed retention economics → independently synthetic uplift experiment. This is the actual [runner implementation](churn_platform/run_all.py); the **optional MLflow environment is separate**.

**How to inspect without running:** `churn-project --dry-run`. **How to reuse an already generated local model:** `churn-project --skip-training` (requires existing valid artifacts). A new clone does **not** contain `best_churn_model.pkl` or `retention_targeting.csv`; `churn-project` must be run first.

**Why this setup?** Relative paths and CLI dependencies are resolved from the project root. The source CSV and SQL are included, so the default offline pipeline needs neither cloud credentials nor a live server.

> **Before vs Now:** **Before:** readers had to infer script order and which generated files were prerequisites. **Now:** `churn-project` runs the dependency chain with one command, and CI exercises it after an editable package install.

### 3.2 Run individual components

| Goal | Command | Key output |
|---|---|---|
| Train + evaluate | `churn-train` | `best_churn_model.pkl`, `evaluation_results.json`, `decision_results.json`, `retention_targeting.csv` |
| SQL customer mart | `churn-build-mart` | `customer_feature_mart.csv`, `mart_quality_report.json` |
| Retrospective value comparison | `churn-value` | `value_results.json` |
| Historical charts | `churn-report` | `generated/figures/` |
| Log-odds explanations | `churn-explain` | `generated/explanations/` |
| Static monitoring | `churn-monitor` | `generated/monitoring/` |
| Attest local model | `churn-release` | `release_manifest.json` |
| Offer/economic scenarios | `churn-economics` | `generated/economics/` |
| Independent synthetic trial | `churn-uplift-demo` | `generated/uplift/` |

**Why separate CLIs?** Small, independently testable steps are easier to debug, rerun and integrate than a single unstructured script; the top-level runner remains the convenience interface.

> **Before vs Now:** **Before:** outputs required manual script sequencing. **Now:** each business or engineering concern has its own executable and an all-in-one entrypoint.

### 3.3 Optional isolated MLflow setup

The main environment pins pandas **3.1.2**. The tested MLflow **3.6.0** environment uses pandas **2.3.3**, so experiment tracking is **intentionally isolated** rather than forcibly merged into incompatible dependencies.

```bash
python -m venv .venv-tracking
# Windows: .venv-tracking\Scripts\python.exe instead
.venv-tracking/bin/python -m pip install -r requirements-tracking.txt
.venv-tracking/bin/python -m churn_platform.tracking
.venv-tracking/bin/python tests/assert_tracking.py
```

Run `churn-project` or at least `churn-train` in the main environment **before** tracking; the tracking process records an existing model and does not retrain it. More details: [tracking design](docs/mlops_tracking.md).

> **Before vs Now:** **Before:** run history depended on loosely coordinated local outputs. **Now:** MLflow records validated model, dataset and environment lineage in a separate, dependency-compatible local runtime.

---

## 4. Data contracts and SQL feature mart

### 4.1 Customer grain, validation and anomaly handling

**What:** One **7,043-row cross-sectional customer snapshot**, with customer identifier as its grain. The binary target is `Churn`, never a feature.

**How:** [`data.py`](churn_platform/data.py) loads the CSV; [`contracts.py`](churn_platform/contracts.py) validates allowed categories, numeric domains, unique nonempty customer IDs, tenure, service consistency, and valid churn labels. `TotalCharges` is coerced from the source string representation; missing values are allowed only for zero-tenure customers. Invalid records fail instead of being quietly passed through.

**Why:** Invalid categories, impossible combinations, and duplicate customers can contaminate all downstream joins and models. A shared data contract ensures the API, training, and mart agree on what one legitimate customer row means.

**Scale proof:** **7,043 source records**, **7,043 distinct customer grain rows** in the reconstructed SQL mart, with source-to-mart reconciliation checks.

> **Before vs Now:** **Before:** source cleanup was primarily model-specific and easier to bypass. **Now:** strict shared contracts and adversarial tests protect training inputs, relational transforms and API requests.

### 4.2 Four-table relational snapshot and SQL transformations

**What:** A local SQLite mart with `customers`, `subscriptions`, `billing_snapshot`, and `services_snapshot` tables; a SQL customer-feature query produces one row per customer.

**How:** [`mart.py`](churn_platform/mart.py) creates an **in-memory** SQLite database, executes [`schema.sql`](sql/schema.sql), inserts four customer-keyed tables in a transaction, and executes [`customer_features.sql`](sql/customer_features.sql). Checks enforce foreign-key constraints, row count, uniqueness and parity with source fields; mart features include tenure segments, service counts, and historical charge-derived features.

**Why SQLite instead of claiming Kafka/Spark?** The actual dataset has **no event timestamps or transactional stream**. An in-memory relational snapshot is a faithful, reproducible SQL/ETL demonstration; fabricating streaming history would add complexity without evidence.

**Impact:** Verified SQL-versus-Python feature reconciliation, transactional inserts, and a deterministic CSV mart export. **Important:** this is a source **validation/analytical branch**, not the fitted sklearn pipeline's training table.

![Observed churn by contract](docs/figures/contract_churn.svg)

**Context, not causation:** historical churn was **42.71%** (1,655/3,875) for month-to-month contracts, **11.27%** (166/1,473) for one-year contracts, and **2.83%** (48/1,695) for two-year contracts. These differences motivate investigation, not automatic contract changes.

> **Before vs Now:** **Before:** one flat CSV supplied every calculation. **Now:** a transactional, four-table SQL customer mart demonstrates data-engineering grain, quality enforcement and reusable transformations, without inventing a production event pipeline.

---

## 5. Leakage-aware feature engineering and model selection

### 5.1 Fold-local preprocessing

**What:** A fitted sklearn `Pipeline` that constructs derived customer features and pre-processes numeric/categorical variables before classification.

**How:** [`features.py`](churn_platform/features.py) computes charge/tenure and service features. [`modeling.py`](churn_platform/modeling.py) uses a `ColumnTransformer` with median imputation and standardization for numeric variables, most-frequent imputation and `OneHotEncoder(handle_unknown="ignore")` for categorical variables. These steps are **inside** each cross-validation fold, avoiding pre-fitting scalers or imputers on validation rows.

**Why:** Missing data, unseen categories, and differences in numerical scales are real problems in tabular customer snapshots. Encapsulating transformations inside a pipeline reduces preprocessing leakage and makes API scoring consistent with training.

**Limit:** Some derived fields are correlated; neither feature contributions nor associations are causal effects. The model includes potentially sensitive fields, so subgroup audits and governance remain important.

> **Before vs Now:** **Before:** feature transformations could be harder to reproduce between training and inference. **Now:** feature construction, imputation, scaling, encoding and classification are one validated, serializable sklearn pipeline.

### 5.2 Three-model benchmark, one selected estimator

**What:** Compare Logistic Regression, Random Forest and XGBoost under the same development-only five-fold stratified CV protocol.

**How:** `GridSearchCV(scoring="average_precision")` fits predefined hyperparameter grids. With **random_state=42**, **5,634 development** and **1,409 untouched holdout** rows, the selected model is Logistic Regression with `C=10`, `class_weight=None`. The winner is selected on development CV, not by chasing the holdout labels.

**Why Average Precision?** Only **26.54%** of holdout records are positive; a model can look accurate by predominantly predicting non-churn. Average Precision measures the usefulness of the ranking across precision/recall trade-offs.

| Development CV model | Mean Average Precision |
|---|---:|
| **Logistic Regression** | **0.6730** |
| XGBoost | 0.6656 |
| Random Forest | 0.6579 |

![Reproducible cross-validation model comparison](docs/figures/cross_validation.svg)

**Impact:** Logistic Regression was the top **tested** configuration, not a claim that logistic models universally beat boosting. Its linear log-odds form additionally makes exact score attribution practical.

> **Before vs Now:** **Before:** multiple algorithms existed without an equally clear reproducible decision criterion. **Now:** a fixed split, fold-local pipeline, controlled search space, explicit Average Precision criterion, and golden regression fixture determine the chosen classifier.

### 5.3 Untouched holdout validation

**What:** Evaluate the selected model at the default classifier cutoff and by threshold-independent ranking.

**How:** [`evaluation.py`](churn_platform/evaluation.py) calculates accuracy, precision, recall, Average Precision, PR-AUC and confusion matrix. [`tests/fixtures/batch01_reference.json`](tests/fixtures/batch01_reference.json) freezes the expected benchmark.

| Metric (1,409 held-out customers) | Verified result |
|---|---:|
| Accuracy | **0.8055** |
| Precision at 0.50 | **0.6678** |
| Recall at 0.50 | **0.5321** |
| Average Precision | **0.6652** |
| PR-AUC (trapezoidal) | **0.6644** |
| True negatives / false positives | **936 / 99** |
| False negatives / true positives | **175 / 199** |

![Measured holdout precision-recall curve](docs/figures/precision_recall.svg)

**Why keep holdout untouched?** It is an independent measurement of the fixed training/selection procedure. It should not be used to fit preprocessing, select hyperparameters, choose thresholds or pick a winning economic policy.

> **Before vs Now:** **Before:** scores existed, but preserving exact comparability through future engineering work was difficult. **Now:** every meaningful pipeline refactor must preserve a **frozen 1,409-row benchmark** and pass numerical regression checks.

---

## 6. Risk thresholds and capacity-aware targeting

### 6.1 Development-selected F2 threshold

**What:** A transparent high-recall churn-review cutoff, separate from the standard `0.50` classifier decision.

**How:** [`decision.py`](churn_platform/decision.py) creates **five-fold out-of-fold development probabilities** for the selected model specification, then chooses the threshold maximizing **F2**. F2 weighs recall more heavily than precision; the test labels do not determine this cutoff.

**Why:** Missing a likely churner can matter when reviews are cheap and the retention team needs broad coverage. But a lower threshold also expands outreach workload.

| Holdout decision rule | Review list | Precision | Recall |
|---|---:|---:|---:|
| Default `0.50` cutoff | 298 | **66.78%** | **53.21%** |
| Development F2 `0.15545` | 744 | **44.89%** | **89.30%** |

![Default versus development-selected threshold](docs/figures/retention_policy.svg)

**Caution:** The model specification was selected on the same overall development data used to produce OOF threshold scores. This is **not fully nested cross-validation**, so treat the development F2 estimate as exploratory; holdout data are still reserved for retrospective evaluation.

> **Before vs Now:** **Before:** the default 0.50 classification threshold implicitly determined customer targeting. **Now:** a separately documented, development-chosen decision threshold makes the recall-versus-workload trade-off explicit.

### 6.2 Top-K contact budgets and targeting lift

**What:** A rank-based alternative when the team can contact only a fixed number of customers.

**How:** Sort untouched-holdout probabilities and evaluate predetermined top **5%, 10%, 20%, 30%** subsets. Lift divides Precision@K by **26.54%** observed holdout churn prevalence.

| Budget | Customers | Observed churners | Precision@K | Recall@K | Lift |
|---|---:|---:|---:|---:|---:|
| Top 5% | 71 | 61 | **85.92%** | 16.31% | **3.24×** |
| **Top 10%** | **141** | **110** | **78.01%** | 29.41% | **2.94×** |
| Top 20% | 282 | 191 | 67.73% | 51.07% | 2.55× |
| Top 30% | 423 | 248 | 58.63% | 66.31% | 2.21× |

![Observed top-K churn lift](docs/figures/top_k_lift.svg)

**Why report both threshold and top-K?** Threshold decisions answer *who exceeds a fixed risk rule*; top-K decisions answer *whom to review first when capacity is fixed*. In the current API, `/predict/batch` **first filters by the development threshold**, then fills capacity from that eligible pool; it may therefore contact *fewer* than K customers.

> **Before vs Now:** **Before:** a binary classification result offered little guidance for constrained outreach teams. **Now:** there are **auditable capacity policies**, customer-level rankings, and numerical precision/lift comparisons at predeclared budgets.

---

## 7. Retrospective value coverage, not revenue saved

**What:** Compare two predefined ways to rank customer accounts: churn risk alone and a **risk × MonthlyCharges** priority index.

**How:** [`value.py`](churn_platform/value.py) joins scored holdout IDs to **observed** churn labels and monthly charges strictly for retrospective *evaluation*. It reports observed churn coverage and monthly-charge sums for customers historically labeled as churners.

**Why:** A company may care both about how many at-risk customers are reviewed and the monthly-charge magnitude attached to them. But one static snapshot cannot reveal customer lifetime value, how much an offer would save, or the success of a treatment.

| Top-10% historical ranking | Risk-only | Risk × MonthlyCharges |
|---|---:|---:|
| Customer contacts | **141** | **141** |
| Actual historical churners identified | **110** | **103** |
| Observed precision | **78.01%** | **73.05%** |
| Monthly charges of historical churners | **$8,656.05** | **$8,892.50** |

![Descriptive risk versus monthly-charge prioritization](docs/figures/value_prioritization.svg)

**Interpretation:** Risk-only found **seven more** historical churners; charge-weighting covered approximately **$236.45 more** in observed monthly charges attached to selected historical churners. Neither figure is **recovered revenue**. The code treats risk × charges as a **priority index**, not as calibrated expected financial loss.

> **Before vs Now:** **Before:** monetary quantities risked being described as customer lifetime value or cost savings. **Now:** the two ranking policies have explicitly defined **descriptive** outcomes and cannot be mistaken for observed intervention ROI.

---

## 8. Explainable churn-risk scores

### 8.1 Global model log-odds decomposition

**What:** The actual fitted Logistic Regression's transformed-feature contributions, aggregated across the 1,409 holdout predictions.

**How:** [`explanations.py`](churn_platform/explanations.py) uses the fitted preprocessing and classifier coefficients. Individual terms are calculated in **log-odds units**; their sum plus the intercept reproduces the model decision score, and the logistic transform reproduces its probability. It does **not** call SHAP and does **not** estimate treatment effects.

**Why:** A transparent decomposition is useful to audit what the model used, detect implausible signals, and explain model mechanics to technical and nontechnical reviewers.

| Largest mean absolute transformed-feature contribution | Mean absolute log-odds |
|---|---:|
| `MonthlyCharges` | **1.3175** |
| `TotalCharges_log` | **0.8624** |
| `ServiceCount` | **0.7634** |

![Exact fitted-model global attribution](docs/explanations/global_log_odds.svg)

> **Before vs Now:** **Before:** feature-importance narratives could be confused with generic or stale SHAP-style commentary. **Now:** saved graphs derive from an **exact additive decomposition of the deployed fitted pipeline** with numerical parity checks.

### 8.2 Individual score audit

**What:** Explain a particular customer score while avoiding a public identifier in the committed illustrative chart.

**How:** `POST /explain` accepts the same customer contract as `POST /predict`. The model intercept, positive contributions, negative contributions, and residual terms reconstruct the original log-odds. The anonymized highest-scoring held-out case has probability **0.94323**, log-odds **2.81027**, and intercept **−0.39335**. Maximum saved-prediction discrepancy: **0**.

![Anonymized customer contribution decomposition](docs/explanations/example_log_odds.svg)

**Why not interpret these as causes?** A strong fitted association for fiber internet or a month-to-month contract does not prove that changing either would prevent churn. An explanation describes **the model**, not a randomized experiment.

> **Before vs Now:** **Before:** an individual high-risk score had no rigorously reconstructed provenance. **Now:** the API and anonymized figure give **exact, testable fitted-model contributions** without exposing the customer's real ID in the published chart.

---

## 9. Inference and retention API

**What:** A local FastAPI service for health checks, validated single/batch churn scoring, fitted-model explanations, and conditional retention planning.

**How:** After `churn-project` has produced the local release manifest, start:

```bash
uvicorn churn_platform.api:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000/docs** for Swagger/OpenAPI and the complete `Customer` and `Batch` request schemas.

| Endpoint | Meaning | Decision guarantee |
|---|---|---|
| `GET /health` | Local readiness and fixed selected threshold | Only becomes available after startup checks |
| `POST /predict` | Validated customer churn score | Fitted sklearn model output |
| `POST /explain` | Same score plus additive log-odds terms | No causal treatment explanation |
| `POST /predict/batch` | Threshold-eligible, risk-sorted contacts up to capacity | Risk-only policy; can return fewer than capacity |
| `POST /retention/plan` | Offer hypothesis, assumed incremental net value, contact flag | **Scenario-based** net-value priority; no validated treatment effect |

**Why Pydantic and local fail-closed startup?** Pydantic rejects missing fields, bad categories, incompatible service configurations and duplicate IDs in batch requests. API startup checks the release manifest and validates the saved estimator against golden reference predictions and the recorded holdout metrics **before exposing endpoints**.

**Impact:** The app has been checked against the saved batch predictions on **all 1,409 holdout customers**, with exact validated score parity. It is a **local demonstration API**, not authenticated production deployment; never expose it to untrusted traffic or load untrusted joblib files.

> **Before vs Now:** **Before:** end users needed direct Python calls and could bypass consistent request validation. **Now:** documented local API endpoints share strict schemas, selected-model scoring, explanations, contact policies and startup artifact checks.

---

## 10. Three-level retention decision intelligence

The three levels solve progressively more ambitious questions. **Their numerical outputs have different sources of truth.**

### 10.1 Level 1 — Candidate interventions and no-contact recommendations

**What:** Recommend one eligible candidate action per customer: **onboarding**, **service review**, **voluntary plan review**, **general care check**, or **no contact**.

**How:** [`economics.py`](churn_platform/economics.py) defines deterministic eligibility using tenure (≤ 6 months), service/technical-support configuration, and month-to-month contract status. It evaluates each eligible action's modeled net value using explicit assumed costs/effectiveness. It never uses observed holdout churn labels, gender, or senior-citizen status to select an offer. No-contact has **zero incremental action cost and contribution**.

**Why rules rather than a real offer recommender?** The Telco CSV has **no contacted/not-contacted assignment, offer identifier, customer response, or post-treatment outcome**. A treatment-prediction model cannot honestly be validated on it. Rules are transparent *hypotheses* suitable for an eventual experiment.

| Highest-scoring **hypothetical** action for the 1,409 holdout customers | Customers |
|---|---:|
| **No contact** | **976** |
| Service review | 338 |
| Voluntary plan review | 60 |
| Onboarding support | 35 |
| Total | **1,409** |

![Rule-based action distribution](docs/economics/action_mix.svg)

**Important:** **433** accounts receive some *positive-net scenario action*; this does not mean 433 customers will be retained, and **no-contact does not mean terminating service or denying customer support**. The default 10% campaign budget still contacts only up to 141 accounts.

> **Before vs Now:** **Before:** the system could rank churn risk but not express an action or the option to refrain from outreach. **Now:** it produces **transparent, eligibility-checked action hypotheses, expected-case assumptions, and an explicit no-contact comparator**.

### 10.2 Level 2 — Assumption-based financial optimization

**What:** Quantify when an offer might be economically justifiable under stated assumptions, then compare three **predeclared** capacity-ranking policies.

**How:** For customer *i*, action *a*, the implementation models:

```text
gross_increment(i,a) =
    churn_score(i)
  × assumed_preventable_fraction(a)
  × MonthlyCharges(i)
  × assumed_contribution_margin
  × assumed_additional_retained_months

modeled_net(i,a) =
    gross_increment(i,a)
  − contact_cost(a)
  − offer_cost(a)

no_contact modeled incremental value = 0
```

The default illustrative parameters are **60% contribution margin** and **6 extra retained months**, with per-action *fictional* efficacy fractions (**8% general care, 12% onboarding, 18% service review, 20% plan review**) and contact/offer costs. The offer cost is charged **for every contact**, including customers who would not have churned. `choose_contacts` chooses only positive-modelled-net proposals and applies a contact-capacity maximum; the three evaluated priorities are **net benefit**, **risk-only**, and **risk × monthly charges**.

**Why no integer solver?** Under the current problem's **single action per customer, unit contact capacity, and no additional cross-customer constraints**, sorting by positive modeled net value exactly solves the simple maximum-sum allocation. More complex discount inventory, per-channel budgets, or fairness constraints would justify integer programming later.

![Hypothetical profit-vs-capacity curves](docs/economics/profit_vs_capacity.svg)

**Top-10% capacity: 141 contacts; assumption-dependent comparison**

| Selection policy | Hypothetical gross contribution | Assumed costs | **Hypothetical net** |
|---|---:|---:|---:|
| **Net-benefit priority** | $6,128.40 | $2,517.00 | **+$3,611.40** |
| Risk × monthly charges | $6,118.87 | $2,511.00 | +$3,607.87 |
| Risk-only | $5,882.73 | $2,463.00 | +$3,419.73 |

This ranking is optimal **only for its chosen hypothetical assumptions**. It is not a proven financial lift on real customers; the churn score was not independently calibrated as a monetary-risk input.

#### Break-even and uncertainty

![Required effectiveness to cover modeled costs](docs/economics/break_even.svg)

The top-10%-capacity chosen cohort needs a **common assumed preventable-risk fraction of 7.53%** to break even under the uniform-effect sensitivity calculation. The uncertainty scenario uses a **shared triangular efficacy multiplier** (0.2–1.8, mode 1) across the campaign, not observed efficacy errors.

![Scenario Monte Carlo sensitivity, not a frequentist CI](docs/economics/scenario_uncertainty.svg)

For the same 141-contact hypothetical campaign: **5th percentile $238.64**, **95th percentile $6,947.96**; **3.3%** of the 1,000 seeded scenario draws fall below zero. These are *assumption-driven sensitivity quantiles*, **not** confidence intervals or realized loss probabilities.

#### Customer groups: contact or no contact?

![Contract-by-tenure hypothetical net comparison](docs/economics/segment_scenarios.svg)

The group heatmap sums default positive-net action scenarios by **contract × tenure** versus the **zero-increment no-contact baseline**, without a shared campaign-capacity limit. For example, month-to-month, 0–6-month customers (**n=291** in the holdout) contribute **$2,956.61 hypothetical net** if all positive-net suggestions in that group are contacted. This is a simulation **conditional on assumptions**, not actual prevented churn.

**Why display groups?** It helps reviewers inspect concentration of budget assumptions and propose hypotheses for a future experiment. It is not a recommendation to deny service to other groups.

> **Before vs Now:** **Before:** the available "revenue" comparison measured observed monthly charges associated with historical churners, not actionable financial decisions. **Now:** the system can simulate **retain-versus-no-contact incremental economics, explicit costs, budget constraints, break-even sensitivity and financial trade-offs**, with no misleading claim of real ROI.

### 10.3 Level 3 — Real causal-learning algorithm, synthetic experiment

**What:** Demonstrate **T-learner heterogeneous treatment-effect estimation** and policy evaluation on a **separate randomized synthetic dataset**, while preserving the fact that real Telco records lack intervention labels.

**How:** [`uplift.py`](churn_platform/uplift.py) generates 6,500 synthetic customers with a randomized treatment assignment (Bernoulli 0.5), simulated binary churn outcomes and **known simulator potential-outcome probabilities**. It trains a distinct Random Forest for treated and untreated arms using **pre-treatment features only**, producing:

```text
Estimated churn reduction (individual, synthetic) =
    predicted P(churn | untreated, X)
  − predicted P(churn | treated, X)
```

The test set is held out (4,550 train / 1,950 evaluation). A randomized difference in group churn estimates overall treatment impact; synthetic oracle probabilities are used **only for evaluation**, not to train the model.

**Why a T-learner?** Two standard supervised classifiers provide an auditable starting point for heterogeneous treatment effects. A full real-world personalized retention model needs randomized or properly logged treatment/exposure data and an explicit outcome horizon; using synthetic labels as if they were Telco ground truth would be invalid.

| **Synthetic-only** evaluation | Numeric result |
|---|---:|
| Simulated train / test | **4,550 / 1,950** |
| Generator's mean true held-out effect | **10.04 percentage points** |
| Learned mean held-out effect | **8.85 percentage points** |
| CATE RMSE against simulator truth | **0.0684** (probability scale) |
| CATE correlation to simulator truth | **0.676** |
| Randomized estimated average effect | **12.94 percentage points** |
| Approximate 95% CI on randomized ATE | **8.87–17.01 percentage points** |

![Learned versus true simulated effect, ranked deciles](docs/uplift/uplift_deciles.svg)

**Synthetic policy comparison (top 20%, 390 simulated customers)**

| Synthetic allocation | Expected incremental simulated contribution |
|---|---:|
| No contact | $0 |
| Learned T-learner priority | **$10,929.05** |
| Learned untreated churn-risk priority | $10,718.59 |
| **Oracle upper bound** (evaluation only) | $14,061.35 |

![Simulated allocation values; NOT actual profits](docs/uplift/synthetic_policy_value.svg)

**Interpretation:** In this one simulation, learned uplift slightly outperformed the separately learned risk-only comparator, and both fell below the unattainable oracle. **It does not validate an uplift offer for any real Telco account.** A different simulation or trial may not preserve that ordering.

> **Before vs Now:** **Before:** churn prediction might be confused with predicting who would respond to an offer. **Now:** a real T-learner is **trained and evaluated on transparently synthetic randomized data**, demonstrating the exact additional evidence required to move toward causal intervention decisions.

---

## 11. Operational integrity, monitoring and governance

### 11.1 Snapshot input drift diagnostics

**What:** Numeric **Population Stability Index (PSI)** for tenure and monthly charges; categorical **Total Variation Distance (TVD)** for contract, internet service and payment method.

**How:** [`monitoring.py`](churn_platform/monitoring.py) uses the original **5,634 development** customers as a reference and the **1,409 holdout** customers as an input-only candidate, with PSI review heuristic **> 0.20** and TVD **> 0.10**. For new **unlabeled** candidate files, `churn-monitor --candidate path/to/unlabeled.csv` checks required features, domains, unique IDs, numeric ranges, and rejects outcome labels.

**Why:** Input quality and distribution sanity checks matter even when a model fits the initial benchmark. But a random train/holdout split of one static sample **cannot establish production drift over time**.

| Input check on the historical split | Value | Predeclared review heuristic |
|---|---:|---:|
| Tenure PSI | **0.0066** | > 0.20 |
| MonthlyCharges PSI | **0.0124** | > 0.20 |
| Contract TVD | **0.0047** | > 0.10 |

![Numeric and categorical distribution sanity checks](docs/monitoring/input_distributions.svg)

No heuristic exceeded its limit in the snapshot comparison. This is **a static consistency check**, not proof of future population stability, automatic drift remediation, or measured degradation.

> **Before vs Now:** **Before:** model validation ended after the initial holdout. **Now:** an independently callable input-monitoring layer audits candidate distributions and schema failures, while documenting that genuine time-based monitoring still requires deployment data.

### 11.2 Subgroup model diagnostics

**What:** Aggregated precision, recall, Average Precision and observed prevalence by gender, senior-citizen status and contract on the unchanged holdout.

**How:** Evaluate the development-selected fixed threshold separately for each observed subgroup, suppressing unstable performance metrics when a group has fewer than **50 members** or fewer than **20 observed churners**. For contract, observed holdout recall was **95.44%** (314/329) for month-to-month and **55.56%** (20/36) for one-year customers. The two-year contract group has **9 observed churners**, so its outcome metrics are suppressed.

**Why:** Performance can vary across groups even when aggregate accuracy looks reasonable. These audits surface questions for a human review; they are **not fairness certification**, proof of discrimination, or license for demographic treatment targeting.

![Sample-size-aware holdout subgroup recall](docs/monitoring/subgroup_recall.svg)

> **Before vs Now:** **Before:** a single overall model score could conceal differences in subgroup reliability. **Now:** diagnostics disclose subgroup denominators, preserve a common fixed decision threshold, and suppress insufficiently supported results.

### 11.3 Fail-closed model-artifact verification

**What:** A trusted-local release gate protecting the relationship between stored model, decision policy and evaluation reports.

**How:** [`release.py`](churn_platform/release.py) validates the existing frozen benchmark and a **golden set of nine fitted-model prediction scores**. It recomputes holdout metrics, binds the model/joblib, evaluation report and decision report through SHA-256 hashes, and writes a **local** `release_manifest.json`. The API validates manifest bytes before loading the trusted local model, then repeats model-score consistency checks. Tests replace or modify a model to ensure failure rather than silent scoring.

**Why:** An accidentally swapped model or stale report can make apparently valid API decisions untrustworthy. A hash alone does not establish that a model produced the published numbers; reference predictions and recomputed metrics add a useful independent consistency challenge.

**Boundary:** GitHub source-controlled golden tests are **not cryptographic signatures or an authenticated model registry**. Joblib files must come from trusted local sources. The service has no production authentication/TLS, remote approval, observed intervention telemetry, or automatic retraining.

> **Before vs Now:** **Before:** a saved model could be loaded without guaranteed agreement with the evaluation claimed for it. **Now:** startup verifies file integrity **and actual fitted-model prediction identity**, failing closed on mismatched local artifacts.

---

## 12. Experiment lineage, CI and automated reproducibility

### 12.1 Local MLflow lineage

**What:** Log the already evaluated model and important evidence in a local experiment backend.

**How:** [`tracking.py`](churn_platform/tracking.py) writes MLflow experiment metadata to a local SQLite backend and artifacts to the filesystem. The recorded lineage includes dataset/model SHA-256, selected hyperparameters, validation metrics, Git commit and package/environment details. It does **not** retrain the model, promote it to a registered model, or host a production tracking server.

**Why:** Reproducing an outcome requires knowing **which input bytes, trained artifact, code revision, and parameter choices** produced it.

**Impact:** The stored model, metadata and output hashes are read back and checked in an isolated MLflow environment. See [full MLOps contract](docs/mlops_tracking.md).

> **Before vs Now:** **Before:** experiments were mostly local files without an auditable lineage record. **Now:** a separate MLflow tracking run binds the selected fitted model and reproducibility metadata without modifying benchmark outputs.

### 12.2 GitHub Actions as the integration contract

**What:** A repeatable PR validation workflow for the whole project.

**How:** [`.github/workflows/validate.yml`](.github/workflows/validate.yml) installs Python **3.11** dependencies, runs the SQL mart, unit tests, old-vs-new regression comparison, threshold/holdout checks, release integrity, economic and synthetic causal analyses, API parity, exact explanation reconstruction, and the unified `churn-project --skip-training` command. It additionally installs a **separate MLflow virtual environment** for tracking verification.

**Why:** A repository is only credible as an engineering artifact if someone can run its components together after cloning, and if later edits cannot silently invalidate its numerical claims.

**Most recently verified pre-documentation CI:** **37 main unit tests + 3 tracking tests**, **46 successful steps**, fixed holdout model baseline, and all published generated-figure/JSON interpretation checks.

**Source-of-truth figures:** The repository contains **19 SVGs**—eight historical model/retention figures, two explanation charts, two monitoring charts, five financial scenario charts, and two independent synthetic uplift charts. Each gallery includes machine-readable data and interpretations. CI regenerates and compares source evidence rather than depending on hand-drawn screenshots.

> **Before vs Now:** **Before:** a collection of scripts could produce attractive results without full-project integration guarantees. **Now:** CI re-executes all engineering layers, preserves the original numerical model benchmark, tests safety/quality assertions, and verifies 19 versioned data-generated visualizations.

---

## 13. Repository map and generated artifacts

```text
Customer_churn_Prediction/
├── README.md                      # This CV-oriented reproducibility and design guide
├── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── Customer_Churn_Prediction.py   # Backward-compatible legacy entrypoint
├── pyproject.toml                 # Package, exact dependencies and CLI entrypoints
├── requirements.txt              # Editable base installation
├── requirements-tracking.txt     # Isolated MLflow dependencies
├── churn_platform/
│   ├── contracts.py, data.py      # Strict customer validation and source loading
│   ├── config.py, features.py     # Feature definitions and engineered fields
│   ├── mart.py                    # SQLite relational snapshot builder
│   ├── modeling.py, training.py   # Fold-local CV, fitted model and outputs
│   ├── evaluation.py, decision.py # Holdout metrics, thresholds, top-K ranking
│   ├── inference.py, api.py       # Saved-model scoring and FastAPI endpoints
│   ├── explanations.py            # Exact fitted-model log-odds attributions
│   ├── value.py, reporting.py     # Descriptive value and reproducible charts
│   ├── economics.py               # Offer rules, no-contact, assumed economics
│   ├── uplift.py                  # SEPARATE synthetic randomized T-learner
│   ├── monitoring.py, release.py  # Input audits and trusted-local integrity
│   ├── tracking.py                # Local isolated MLflow lineage
│   └── run_all.py                 # Ordered churn-project execution
├── sql/
│   ├── schema.sql                 # Four customer-keyed snapshot tables
│   └── customer_features.sql      # SQL engineering outputs
├── docs/
│   ├── problem_statement.md      # Scope and evidence contract
│   ├── mart_architecture.md      # Customer grain, SQL design and parity
│   ├── api.md                     # Local scoring API
│   ├── mlops_tracking.md          # MLflow lineage and virtualenv split
│   ├── operations.md              # Monitoring and release guardrails
│   ├── retention_decisions.md     # Rules, economics, synthetic trial walkthrough
│   ├── figures/                  # 8 measured historical/model SVGs + metrics JSON
│   ├── explanations/             # 2 exact model-attribution SVGs + summary JSON
│   ├── monitoring/               # 2 cross-sectional diagnostics SVGs + JSON
│   ├── economics/                # 5 hypothetical-finance SVGs + summary JSON
│   └── uplift/                   # 2 SYNTHETIC causal SVGs + summary JSON
├── tests/
│   ├── test_*.py                 # 37 primary and 3 isolated tracking tests
│   ├── assert_*.py               # End-to-end, release, API and chart evidence checks
│   └── fixtures/                 # Frozen numerical and model-score references
└── .github/workflows/validate.yml
```

**What is committed?** Source code, the original example dataset, contracts, SQL, reproducible tests, frozen fixtures, **19 versioned SVGs**, verified JSON numeric summaries, and interpretation narratives.

**What is generated locally?** Joblib model, holdout predictions, evaluation/decision JSON, local mart CSV, local release manifest, tracking stores, and regenerated `generated/` figure/report folders. These files are covered by [`.gitignore`](.gitignore); in particular, **customer-level action-scenario CSVs are not published in `docs/`**.

**Why this organization?** Separating versioned **evidence and source** from ephemeral run artifacts avoids committing large or sensitive per-customer exports while allowing the numerical story to be audited from Git.

> **Before vs Now:** **Before:** code, plots, datasets and experiment claims were difficult to navigate in one repository. **Now:** every major package, SQL step, validation gate and result gallery has an explicit location and purpose, aligned to one retention-decision workflow.

---

## 14. CV and interview-ready engineering highlights

These statements are deliberately scoped to **what the checked-in implementation and passing CI actually demonstrate**.

| Engineering capability | Defensible, metrics-backed accomplishment |
|---|---|
| **End-to-end ML pipeline** | Built a Python/scikit-learn churn pipeline on **7,043** customer snapshots with fold-local preprocessing and five-fold hyperparameter search across **3 model families**; selected Logistic Regression with **0.6652 holdout AP** |
| **SQL data engineering** | Implemented a validated **four-table SQLite customer snapshot mart**, SQL customer-level feature transformations, transactional loading, strict data contracts and row-level/source-to-mart reconciliations |
| **Decision intelligence** | Added a development-only F2 operating threshold (**89.3% holdout recall** at the chosen cutoff) and top-10% prioritization detecting **110/141** observed churners (**2.94× lift**) |
| **Explainable inference** | Served validated churn scores and **exact additive log-odds decompositions** through FastAPI; reconciled **1,409/1,409** saved holdout scoring cases |
| **Scenario optimization** | Created a transparent offer/no-contact planner and capacity-based hypothetical economics; **141 selected** at 10% contact capacity under a **$3,611 modeled net** *assumption-based scenario*—not realized ROI |
| **Causal ML demonstration** | Trained a randomized-trial **synthetic T-learner** (4,550 training / 1,950 evaluation) with known simulation potential outcomes, holdout CATE RMSE **0.0684**, and policy comparisons *strictly in simulation* |
| **MLOps and governance** | Added MLflow local artifact lineage, model/source SHA-256, golden prediction and holdout rechecks, input quality monitoring, support-aware subgroup audits, and **46-step passing PR CI** |
| **Reproducibility** | Delivered `churn-project` as one-command offline orchestration, 40 main/tracking unit tests, end-to-end API/regression/chart checks, and **19 versioned generated SVGs** |

### Sample résumé description

> **Customer Retention Intelligence Platform — Python, SQL, scikit-learn, FastAPI, MLflow, GitHub Actions**  
> Developed a reproducible telecom churn risk-scoring and retention decision-support system for **7,043 customers**. Built a validated four-table SQL snapshot mart, leakage-aware model pipeline (holdout AP **0.6652**), top-10% customer ranking (**78.0% Precision@K, 2.94× lift**), explainable FastAPI scoring, release-integrity controls, and automated CI. Extended the platform with transparent action/no-contact rules, explicitly hypothetical campaign-economic sensitivity analysis and an isolated **synthetic** T-learner demonstration; published **19 reproducible SVG reports** and verified results through **46 successful CI steps**.

**Why this framing?** It emphasizes *business decisions enabled, architecture implemented, correct empirical denominators and engineering guarantees*. It deliberately does not imply production usage, actual prevented cancellations, causal effects on real Telco accounts or money saved.

> **Before vs Now:** **Before:** the CV story was simply “built a churn prediction model.” **Now:** it can accurately describe an **integrated data engineering, applied ML, decision support, explainability, MLOps, and simulated causal inference portfolio** with traceable quantitative evidence.

---

## 15. Evidence boundaries and next real-world milestone

| Current evidence | What it **cannot** establish |
|---|---|
| Historical held-out churn labels and model scores | Future performance under population changes or after outreach |
| Descriptive contract, tenure, service and charge patterns | Causal benefits of changing customer plans, charging policies or service features |
| Risk-only and risk × charges ranking | Forward CLV or *recoverable* revenue |
| Assumed margins, prevention fractions and contact costs | Actual campaign ROI, avoided cancellation, or measured profitability |
| Randomized treatment **simulation** | Real customer-level uplift or a validated real offer-recommendation system |
| Local MLflow, SHA-256 and score challenges | Signed production provenance, authentication, TLS or permissioned model registry |
| Static input PSI/TVD and subgroup diagnostics | Live production drift, automated retraining, fairness certification or disparate-treatment approval |
| Successful Ubuntu/Python 3.11 CI | A promise of identical installations on every OS or cloud deployment readiness |

**The correct next data milestone:** Run an ethically designed randomized retention pilot. Collect customer attributes **before** intervention, eligibility, offer arm, randomized assignment/propensity, actual contact and offer costs, a fixed-horizon cancellation outcome, and customer feedback. With those records, estimate **incremental retention** and **incremental net contribution**, evaluate protected-group reliability, and compare learned policy value against a randomized baseline. Until then, the decision engine remains an audited prioritization system with hypothetical financial sensitivity.

**Primary evidence links:** [Source benchmark](tests/fixtures/batch01_reference.json) · [Measured churn and rankings](docs/figures/metrics.json) · [Exact explanations](docs/explanations/summary.json) · [Monitoring diagnostics](docs/monitoring/summary.json) · [Assumption-based economics](docs/economics/summary.json) · [Independent synthetic trial](docs/uplift/summary.json) · [Implementation verification](.github/workflows/validate.yml).

> **Before vs Now:** **Before:** the project could overstate the evidence as "real business savings" or real intervention recommendations. **Now:** it clearly identifies which outputs are **measured, descriptive, assumption-based, or synthetic**, making its portfolio claims substantially more credible.

---

**License:** See [LICENSE](LICENSE). **Dataset:** IBM Telco Customer Churn sample included for reproducible educational research. **Scope:** Local, offline, auditable applied ML and data-engineering demonstration; **not** an authenticated production service.