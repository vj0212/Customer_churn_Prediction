# Synthetic causal-uplift demonstration (Level 3)

This is a genuinely trained T-learner, **but it is NOT trained on the Telco
data**, which has no recorded offer assignment or retention response.
Synthetic data are generated from an explicit simulator with randomized
treatment and heterogeneous outcome probabilities.

- Synthetic train/test sizes: **4,550 / 1,950**.
- True average held-out simulated effect: **10.04%**.
- Estimated average held-out effect: **8.85%**.
- Synthetic true-CATE RMSE: **0.0684 probability points**.
- Correlation with known synthetic effect: **0.676**.
- Randomized difference-in-churn estimate: **12.94%**
  (normal approximate 95% CI
  **8.87% to
  17.01%**).

![Synthetic heldout uplift deciles](uplift_deciles.svg)

This comparison is possible because the synthetic generator provides oracle
potential-outcome probabilities. No individual causal treatment effects
would be directly observed in a genuine real-world A/B test.

![Synthetic policy-value comparison](synthetic_policy_value.svg)

Top 20% capacity evaluates learned uplift, **learned untreated churn-risk**,
and an oracle bound
against no contact. Values are based on **known simulated potential
outcomes and fictional contact economics**, not measured company profit.
The oracle is never used to train the T-learner.

## Run locally

```bash
python -m pip install -r requirements.txt
churn-uplift-demo
```

All artifacts are written to `generated/uplift/` and CI validates
reproducible simulation results. For actual offer optimization, collect
pre-contact features, randomized assignment/propensities, offer costs and
retention outcomes at a fixed horizon before training a real-world uplift
estimator.
