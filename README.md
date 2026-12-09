> **Verified current project:** [Canonical end-to-end problem statement and evidence limits](docs/problem_statement.md).
> The historical write-up below includes superseded metrics, old commands, and
> unsupported claims (including SHAP/CLV/savings). Treat [CI-verified model results](docs/figures/interpretation.md)
> and [current source code](churn_platform/) as authoritative until the final documentation rebuild.


💡Customer Churn Prediction Project

 📋 Table of Contents

1. [Project Overview](https://chatgpt.com/c/6863cd17-0c5c-8005-92b1-77bec8678e20#project-overview)
2. [Dataset Description](https://chatgpt.com/c/6863cd17-0c5c-8005-92b1-77bec8678e20#dataset-description)
3. [Environment & Requirements](https://chatgpt.com/c/6863cd17-0c5c-8005-92b1-77bec8678e20#environment--requirements)
4. [Installation](https://chatgpt.com/c/6863cd17-0c5c-8005-92b1-77bec8678e20#installation)
5. [Project Structure](https://chatgpt.com/c/6863cd17-0c5c-8005-92b1-77bec8678e20#project-structure)
6. [Exploratory Data Analysis (EDA)](https://chatgpt.com/c/6863cd17-0c5c-8005-92b1-77bec8678e20#exploratory-data-analysis-eda)
7. [Feature Engineering](https://chatgpt.com/c/6863cd17-0c5c-8005-92b1-77bec8678e20#feature-engineering)
8. [Modeling](https://chatgpt.com/c/6863cd17-0c5c-8005-92b1-77bec8678e20#modeling)
    - [Logistic Regression](https://chatgpt.com/c/6863cd17-0c5c-8005-92b1-77bec8678e20#logistic-regression)
    - [Random Forest](https://chatgpt.com/c/6863cd17-0c5c-8005-92b1-77bec8678e20#random-forest)
    - [XGBoost](https://chatgpt.com/c/6863cd17-0c5c-8005-92b1-77bec8678e20#xgboost)
9. [Evaluation & Results](https://chatgpt.com/c/6863cd17-0c5c-8005-92b1-77bec8678e20#evaluation--results)
10. [Insights & Recommendations](https://chatgpt.com/c/6863cd17-0c5c-8005-92b1-77bec8678e20#insights--recommendations)
11. [Usage](https://chatgpt.com/c/6863cd17-0c5c-8005-92b1-77bec8678e20#usage)
12. [Future Work](https://chatgpt.com/c/6863cd17-0c5c-8005-92b1-77bec8678e20#future-work)
13. [References](https://chatgpt.com/c/6863cd17-0c5c-8005-92b1-77bec8678e20#references)

---

 🔍 Project Overview

Predicting customer churn is critical for telecommunications companies to reduce revenue loss and retain high-value customers. This project leverages machine learning techniques to:

- **Analyze** customer behavior patterns
- **Identify** key drivers of churn
- **Build** predictive models with strong performance on imbalanced data
- **Provide** actionable business recommendations

The final deliverables include a cleaned dataset, trained model artifact, performance metrics, and visual interpretations (SHAP, PCA clusters).

---
 📂 Dataset Description

- **Source**: Telco Customer Churn dataset (7,032 records, 20 features).
- **Key Features**:
    - `gender`, `SeniorCitizen`, `Partner`, `Dependents`
    - `tenure`, `PhoneService`, `MultipleLines`, `InternetService`
    - `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`
    - `StreamingTV`, `StreamingMovies`, `Contract`, `PaperlessBilling`
    - `PaymentMethod`, `MonthlyCharges`, `TotalCharges`
    - **Target**: `Churn` (0 = No, 1 = Yes)

---
🛠️ Environment & Requirements

- Python 3.8+
- Libraries:
    - pandas, numpy, scikit-learn
    - imbalanced-learn, xgboost, shap
    - matplotlib, seaborn, plotly

```bash
pip install -r requirements.txt

```

---
⚙️ Installation

```bash
git clone https://github.com/username/customer-churn-prediction.git
cd customer-churn-prediction
pip install -r requirements.txt

```

---
 🗂️ Project Structure

```
├── data
│   ├── raw              # Original Telco CSV
│   └── processed        # Cleaned dataset (cleaned_churn_data.csv)
├── notebooks
│   └── EDA.ipynb        # Exploratory Data Analysis
├── models
│   └── best_churn_model.pkl
├── src
│   ├── data_preparation.py
│   ├── feature_engineering.py
│   ├── train_models.py
│   └── predict.py
├── visuals              # Plots: boxplots, violin, SHAP, PCA clusters
├── requirements.txt
└── README.md

```

---
🔎 Exploratory Data Analysis (EDA)

1. **Univariate & Bivariate Analysis**:
    - **Boxplots & Violin Plots** for `tenure`, `MonthlyCharges`, `TotalCharges`:
        - Churners have significantly shorter tenure (median ~10 months vs ~38 months) and higher monthly charges (~80–100 vs ~25–75).
        - TotalCharges distributions show skew; churners concentrated at lower total spend.
    - **Density (KDE) Plots**:
        - `tenure`: churners peak at low tenures (<20 months), non-churners show bimodal distribution with peaks at ~20 and ~75 months.
        - `MonthlyCharges`: churners concentrated in mid-to-high charge bands (~60–100), non-churners spread wider with a peak at lower charges (~25–40).
        - `TotalCharges_log`: churners cluster at lower log values (~3.5–7), whereas non-churners peak at higher values (~7–9), indicating higher lifetime spending among retained customers.
2. **Feature Distributions & Transformations**:
    - Skewed distribution in `TotalCharges` addressed via log-transform, yielding clearer separation between churn groups.
3. **Customer Segmentation (PCA + K-Means)**:
    - After reducing dimensions via PCA, K-Means clustering identified four distinct segments with these characteristics:
        
        
        | Cluster | Churn Rate | Avg. CLV | Avg. MonthlyCharges | Avg. Tenure(In Months) |
        | --- | --- | --------  | ---     | ---------------     |
        | 0         |5.7%       | ₹1,919.85 | ₹36.98            | 53.56        |
        | 1         | 15.4%     | ₹5,586.17 | ₹93.63            | 59.81        |
        | 2         | 24.2%     | ₹306.38   | ₹31.80            | 10.60        |
        | 3         | 48.6%     | ₹1,253.17 | ₹81.07            | 15.35        |
    - **Insights**:
        - **Cluster 0**: Long-tenure, low-spend customers exhibit the lowest churn (5.7%).
        - **Cluster 1**: High-value, long-tenure segment with moderate churn (15.4%), representing potential upsell targets.
        - **Cluster 2**: New, low-CLV customers face moderate churn (24.2%), requiring onboarding engagement.
        - **Cluster 3**: New-to-mid tenure, mid-spend customers show the highest churn (48.6%), main targets for retention offers.
4. **Churn Pattern Visualization (Bubble Dashboard)**:
    - Bubble chart (`tenure` vs `MonthlyCharges`, bubble size = CLV):
        - High-CLV, new customers with steep monthly charges light up in yellow (high churn probability).
        - Low-CLV long-tenure customers (small blue bubbles) show minimal churn.
5. **SHAP Analysis**:
    - **Global Feature Importance**:
        - Top drivers: `PaymentMethod_Electronic check`, `PaperlessBilling_No`, `Dependents_Yes`, `SeniorCitizen_1`, `Contract_Month-to-month`, `TechSupport_No`, `OnlineBackup_No`, `gender_Male`, `OnlineSecurity_No`, `DeviceProtection_No`.
    - **SHAP Beeswarm Insights**:
        - **PaymentMethod_Electronic check**: Customers using electronic check show the highest positive SHAP values, significantly increasing churn risk.
        - **PaperlessBilling_No**: Absence of paperless billing contributes positively to churn likelihood.
        - **Dependents_Yes**: Having dependents correlates with higher churn probability in many cases, suggesting family plans may require tailored retention offers.
        - **SeniorCitizen_1**: Senior citizens exhibit elevated churn propensity when compared to non-seniors.
        - **Contract_Month-to-month**: Month-to-month contracts show concentrated positive SHAP values, reinforcing higher churn risk for short-term commitments.
        - **Service Breaks**: Lack of tech support, online backup, security, or device protection all push SHAP values positive, indicating service dissatisfaction drives churn.

---
🔧 Feature Engineering

- **Missing Value Handling**: Replaced blanks in `TotalCharges`, imputed median.
- **Encoding**:
    - One-hot encoding for categorical features (e.g., `PaymentMethod_Electronic check`).
    - Binary mapping for Yes/No features.
- **Scaling**: StandardScaler for numerical features.
- **Derived Features**:
    - `CLV` (Customer Lifetime Value)
    - Log-transform of `TotalCharges`
    - Interaction terms (e.g., `SeniorCitizen` × `MonthlyCharges`)

---
🤖 Modeling

### Logistic Regression

- **Pipeline**: ColumnTransformer → LogisticRegression (balanced weights)
- **Performance**:
    - Accuracy: 76.7%
    - Precision: 54.5%
    - Recall: 74.6%
    - AUC-PR: 0.652 — *Best balance of precision & recall*

### Random Forest

- **Parameters**: GridSearchCV tuning
- **Performance**:
    - Accuracy: 78.3%
    - Precision: 59.4%
    - Recall: 57.5%
    - AUC-PR: 0.609

### XGBoost

- **Parameters**: GridSearchCV tuning
- **Performance**:
    - Accuracy: 77.8%
    - Precision: 57.5%
    - Recall: 63.9%
    - AUC-PR: 0.641

**Recommended Model**: Logistic Regression (highest AUC-PR)

---
 📊 Evaluation & Results

| Model | Accuracy | Precision | Recall | AUC-PR |
| --- | --- | --- | --- | --- |
| **LogisticRegression** | 0.7669 | 0.5449 | 0.7460 | 0.6520 |
| XGBoost | 0.7783 | 0.5745 | 0.6390 | 0.6410 |
| RandomForest | 0.7825 | 0.5939 | 0.5749 | 0.6089 |
- **SHAP Analysis**:
    - Top drivers: `PaymentMethod_Electronic check`, `PaperlessBilling_No`, `Dependents_Yes`, `SeniorCitizen_1`.

---
 💡 Insights & Recommendations

1. **Top Churn Correlates**:
    - High monthly charges, electronic payment methods, short-tenure segments.
2. **High-Risk Customer Segments**:
    - New & Month-to-month contracts (55.2% churn)
    - Mid-tenure & Month-to-month (39.6% churn)
3. **Business Actions**:
    - Incentivize longer contracts with discounts/add-ons.
    - Tailored retention campaigns for new/mid-tenure customers.
    - Introduce tiered bundles to lower perceived cost for high monthly spenders.
    - Senior-focused plans and dedicated support.
4. **Financial Impact**:
    - Each 1% churn reduction = ~$4,557 savings per month.
5. **CLV Analysis**:
    - Churn = 0 customers: average CLV ₹2,555.20
    - Churn = 1 customers: average CLV ₹1,531.61
    - Non-churned customers are worth ~66.8% more than churned ones.

---
 🚀 Usage

1. **Predict New Data**:
   ```
    python src/predict.py --input new_customers.csv --model models/best_churn_model.pkl --output predictions.csv
    ```
   
3. **Interpret Predictions**:
    - Use SHAP scripts in `src/interpretation.py` to generate feature impact plots.

---

 🔮 Future Work

- Experiment with advanced ensemble methods (Stacking, AutoML).
- Integrate time-series analysis for churn timing prediction.
- Develop a real-time prediction API with Flask or FastAPI.
- A/B test targeted retention offers to validate impact.

---
📚 References

1. IBM Telco Customer Churn dataset
2. Lundberg SHAP Documentation
3. Scikit-learn ML Pipelines
   

---

## Evidence-backed visual analytics (Batches 1–7)

Eight reproducible, numerical SVG charts are generated from the actual source data
and validated holdout predictions. [Open the full visual report with interpretation,
denominators and caveats](docs/figures/interpretation.md).

### Observed contract churn (cross-sectional, not causal)

![Observed churn rates by contract](docs/figures/contract_churn.svg)

Across 7,043 source records, 1,655/3,875 month-to-month customers (42.71%)
were labeled churned, versus 48/1,695 two-year customers (2.83%).
This association does not imply that changing contracts prevents churn.

### Holdout precision–recall curve

![Precision recall on holdout](docs/figures/precision_recall.svg)

Holdout Average Precision = **0.6652**; underlying churn prevalence =
**374/1,409 = 26.54%**. Distinguish Average Precision from trapezoidal
PR-AUC.

### Retention threshold and campaign capacity

![Retention threshold policy](docs/figures/retention_policy.svg)

The development-selected threshold **0.1555** increased holdout recall from
**53.21%** to **89.30%**, while lowering precision from **66.78%** to
**44.89%** and increasing contacts from **298** to **744**. Threshold
selection used development-fold predictions, never holdout labels.

### Customer-value prioritization (new in Batch 7)

![Observed churn and monthly charge coverage at top K](docs/figures/value_prioritization.svg)

At 10% campaign capacity (141 customers), risk-only ranking captured
**110** observed churners with **8,656.05** in associated monthly charges;
risk × MonthlyCharges captured **103** churners with **8,892.50** in charges.
Neither is actual retained revenue, calibrated expected loss, CLV,
or causal uplift.

The [full illustrated report](docs/figures/interpretation.md) additionally
covers tenure, cross-validation model comparisons, top-K lift and
probability reliability. Rebuild the underlying evidence by running
`churn-train`, `churn-value`, and `churn-report`.

---

## Auditable individual churn explanations (Batch 8)

The [canonical problem statement](docs/problem_statement.md) defines this
repository as an **auditable, capacity-limited customer churn risk review
system**. Batch 8 explains the *same* validated Logistic Regression used by
the batch scorer and FastAPI backend; it does not train a separate model.

### Which transformed signals affect the fitted model most?

![Mean absolute fitted-model log-odds components](docs/explanations/global_log_odds.svg)

Across **1,409 untouched holdout records**, the largest mean absolute
**log-odds** contributions are:
`num__MonthlyCharges` **1.3175**,
`num__TotalCharges_log` **0.8624**, and
`num__ServiceCount` **0.7634**.
These are additive contributions to fitted-model log-odds, **not**
percentage-point changes in risk and **not causal effects**.

### Why does an individual receive a high score?

![Anonymized fitted-model log-odds explanation](docs/explanations/example_log_odds.svg)

The anonymized highest-risk holdout case scored **0.9432**, with
log-odds **2.8103** and fitted-model intercept **−0.3934**.
The chart displays its largest positive and negative contributions.
The full set of modeled terms mathematically reconstructs the score.
The associated customer identifier is intentionally not published.

[View both graphs, exact numerical interpretation, formula and limitations](docs/explanations/interpretation.md).
The [machine-readable explanation report](docs/explanations/summary.json)
preserves the observed metrics and transformed feature names.

Generate the figures after training with `churn-explain`, or obtain the
same customer-level explanation from `POST /explain`. A fitted-model
explanation must **not** be presented as an intervention benefit:
without treatment/outcome data, uplift or actual retained revenue
cannot be determined.

---

## Operational quality monitoring (Batch 9)

The [coherent project problem statement](docs/problem_statement.md) is to
build an **auditable, explainable churn-risk triage system** for a
capacity-constrained retention team, not to claim prevented churn.

### Numeric and categorical distribution checks

![PSI and total variation diagnostics](docs/monitoring/input_distributions.svg)

Comparing the original **5,634 development** and **1,409 holdout** records
within the **same cross-sectional snapshot**:

- Tenure population stability index (PSI): **0.0066**.
- MonthlyCharges PSI: **0.0124**.
- Contract total variation distance (TVD): **0.0047**.
- Neither numeric PSI exceeded the 0.20 review heuristic nor categorical
  TVD the 0.10 review heuristic.

These measure split consistency, **NOT actual production drift over time**.
See the [full monitoring report](docs/monitoring/interpretation.md) for
other monitored features, definitions and thresholds.

### Fairness-aware, subgroup-level model diagnostics

![Fixed-threshold recall by observed subgroup](docs/monitoring/subgroup_recall.svg)

At the **development-selected fixed threshold**, recall is **95.44%**
for month-to-month contracts (314 of 329 observed churners) and **55.56%**
for one-year contracts (20 of 36). The two-year contract subgroup has
only **9 observed churners** and therefore has its recall/AP suppressed
under the minimum-support governance rule (20 churners, 50 members).
Gender and senior-citizen subgroup diagnostics are in the
[full, sample-size-aware report](docs/monitoring/interpretation.md).

Differences in observed subgroup metrics are **not causal evidence**,
fairness certifications or permission to discriminate in customer outreach.

### Fail-closed local model release integrity

`churn-release` verifies the existing frozen model benchmark and writes
a **local SHA-256-bound manifest** for the joblib model, evaluation report
and decision policy. The FastAPI application verifies all three
artifacts and the regression guard *before* deserializing the model.
Missing or mismatched files prevent startup.

This integrity check is **not a signed release attestation**, remote model
registry, authentication gateway or production deployment.

```bash
churn-train
churn-monitor
churn-release
uvicorn churn_platform.api:app --host 127.0.0.1 --port 8000
```

[View the generated SVGs and exact numeric evidence](docs/monitoring/interpretation.md).
