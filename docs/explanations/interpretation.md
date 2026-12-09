# Batch 8 — Explaining the retention risk scorer

This report supports the [single project problem statement](../problem_statement.md):
score customer churn risk, understand fitted-model reasoning, and prioritize
limited review capacity. The original churn classifier is **not retrained**.

## Global log-odds attribution

![Mean absolute holdout contributions](global_log_odds.svg)

Across 1,409 untouched holdout records, the largest mean
absolute **transformed-feature contributions to model log-odds**
are `num__MonthlyCharges` (1.317), `num__TotalCharges_log` (0.862), `num__ServiceCount` (0.763). Magnitude shows model dependence on a feature's encoded
signal and its distribution, **not** an effect of manipulating that feature.
These are direct Logistic Regression terms after preprocessing, **not SHAP**.

## Individual risk explanation

![Anonymized highest-risk case](example_log_odds.svg)

The anonymized highest-scoring holdout case had model score
**0.9432**, model log-odds
**2.8103**, and fitted-model intercept
**-0.3934**.
Largest risk-increasing terms were `num__TotalCharges_log` (+1.606), `cat__InternetService_Fiber optic` (+1.330), `cat__Contract_Month-to-month` (+0.697) (log-odds units).
The displayed positive and negative terms, plus the remaining contributions
and intercept, reconstruct the exact model log-odds, and the logistic transform
reconstructs the probability. The chart omits the real customer identifier.

Maximum discrepancy between fitted-pipeline scores and the validated
holdout prediction export: **0**.

## Evidence limits and next decision

No counterfactual intervention or A/B treatment was recorded by this dataset.
An explanation can say *which fitted-model components contribute to a score*,
but **cannot** say that changing a contract, billing method or other customer
feature would prevent churn. The dataset cannot support a statistically
identified uplift model. Prioritize contacts based on a predeclared policy,
then evaluate actual retention impact only in a future randomized experiment.

## Reproduce

```bash
churn-train
churn-explain
python tests/assert_explanations.py
```
