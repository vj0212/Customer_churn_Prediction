"""Level 3: a real T-learner algorithm on explicitly SYNTHETIC randomized data.

No Telco records or churn labels are used here. Known simulator potential-
outcome probabilities permit an oracle check that real datasets cannot.
Never present these effect estimates or economics as real campaign evidence.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

FEATURES = ("tenure", "monthly_charges", "monthly_contract", "service_issue")
SEED = 20261210


def synthetic_randomized_trial(n=6500, seed=SEED):
    """Generate independent customers, randomly assigned treatment and churn."""
    if not isinstance(n, int) or n < 1000:
        raise ValueError("At least 1000 synthetic trial records required")
    rng = np.random.default_rng(seed)
    tenure = rng.integers(0, 73, n)
    monthly_charges = rng.uniform(20, 115, n).round(2)
    monthly_contract = rng.binomial(1, .58, n)
    service_issue = rng.binomial(1, .28, n)
    untreated = expit(
        -.65 + 1.15 * monthly_contract + .7 * service_issue
        - .028 * tenure + .012 * (monthly_charges - 65)
    )
    # Built-in heterogeneous causal response: larger for service/contract
    # issues, lower for high tenure. These are made-up simulation mechanics.
    structural_effect = np.clip(
        .035 + .12 * service_issue + .065 * monthly_contract
        + .025 * (tenure < 8) - .02 * (tenure > 48), .01, .27
    )
    treated = np.maximum(.005, untreated - structural_effect)
    true_uplift = untreated - treated
    assigned = rng.binomial(1, .5, n)  # genuine randomization by construction
    outcome = rng.binomial(1, np.where(assigned == 1, treated, untreated))
    frame = pd.DataFrame({
        "tenure": tenure, "monthly_charges": monthly_charges,
        "monthly_contract": monthly_contract, "service_issue": service_issue,
        "assigned_treatment": assigned, "observed_churn": outcome,
        # Oracle columns are NEVER passed to any learner.
        "oracle_untreated_probability": untreated,
        "oracle_treated_probability": treated,
        "oracle_true_uplift": true_uplift,
    })
    return frame


def fit_t_learner(train, seed=SEED):
    """Separate random-forest outcome models for each randomized arm."""
    if not set(FEATURES).issubset(train.columns):
        raise ValueError("Missing pre-treatment features")
    if not {"assigned_treatment", "observed_churn"}.issubset(train.columns):
        raise ValueError("Randomized arm/outcome required")
    if not train.assigned_treatment.isin([0,1]).all() or not train.observed_churn.isin([0,1]).all():
        raise ValueError("Binary treatment and observed churn required")
    fitted = {}
    for arm in (0, 1):
        part = train.loc[train.assigned_treatment == arm]
        if len(part) < 200 or part.observed_churn.nunique() != 2:
            raise ValueError("Insufficient randomized-arm support")
        model = RandomForestClassifier(
            n_estimators=80, max_depth=7, min_samples_leaf=35,
            random_state=seed + arm, n_jobs=1
        )
        model.fit(part[list(FEATURES)], part.observed_churn)
        fitted[arm] = model
    return fitted


def predict_uplift(models, frame):
    """E[Y(churn)|untreated,X] - E[Y(churn)|treated,X]."""
    X = frame[list(FEATURES)]
    return (models[0].predict_proba(X)[:, 1] -
            models[1].predict_proba(X)[:, 1])


def randomized_ate_with_ci(holdout):
    """Unadjusted difference in mean churn with randomized assignment."""
    control = holdout.loc[holdout.assigned_treatment == 0, "observed_churn"]
    treated = holdout.loc[holdout.assigned_treatment == 1, "observed_churn"]
    if min(len(control), len(treated)) < 2:
        raise ValueError("Both treatment arms required")
    estimate = float(control.mean() - treated.mean())
    standard_error = float(np.sqrt(
        control.var(ddof=1)/len(control) + treated.var(ddof=1)/len(treated)
    ))
    return {
        "estimated_ate": estimate,
        "normal_95_ci_low": estimate - 1.96 * standard_error,
        "normal_95_ci_high": estimate + 1.96 * standard_error,
        "randomized_control_n": int(len(control)),
        "randomized_treated_n": int(len(treated)),
    }


def synthetic_policy_value(holdout, predicted, predicted_untreated, margin=.60, months=6,
                           contact_cost=5., offer_cost=15., capacity=.20):
    """Oracle *synthetic* expected incremental contribution, not real profit."""
    if (not 0 < capacity <= 1 or len(predicted) != len(holdout)
            or len(predicted_untreated) != len(holdout)):
        raise ValueError("Bad policy budget or prediction length")
    if not np.isfinite(predicted).all() or not np.isfinite(predicted_untreated).all():
        raise ValueError("Nonfinite uplift predictions")
    n = len(holdout)
    limit = int(np.ceil(capacity * n))
    base = (holdout.monthly_charges.to_numpy(float) * margin * months)
    effect = holdout.oracle_true_uplift.to_numpy(float)
    cost = contact_cost + offer_cost
    policies = {
        "learned_t_learner": np.asarray(predicted) * base - cost,
        "churn_risk_only": np.asarray(predicted_untreated, dtype=float) * base - cost,
        "oracle_upper_bound": effect * base - cost,
    }
    records = [{"policy": "no_contact", "contacts": 0,
                "true_synthetic_expected_net": 0.}]
    for name, priority in policies.items():
        order = np.argsort(-priority, kind="stable")
        chosen = order[:limit]
        chosen = chosen[priority[chosen] > 0]
        realized = float(np.sum(effect[chosen] * base[chosen] - cost))
        records.append({
            "policy": name, "contacts": int(len(chosen)),
            "true_synthetic_expected_net": realized
        })
    return records


def run_demo(output="generated/uplift", n=6500, seed=SEED):
    """Reproducible randomized experiment separate from the IBM Telco dataset."""
    data = synthetic_randomized_trial(n, seed)
    train, test = train_test_split(
        data, test_size=.30, random_state=seed, stratify=data.assigned_treatment
    )
    models = fit_t_learner(train, seed)
    estimated = predict_uplift(models, test)
    true = test.oracle_true_uplift.to_numpy(float)
    rmse = float(np.sqrt(np.mean((estimated - true)**2)))
    corr = float(np.corrcoef(estimated, true)[0, 1])
    trial_ate = randomized_ate_with_ci(test)
    predicted_untreated = models[0].predict_proba(test[list(FEATURES)])[:, 1]
    synthetic_values = synthetic_policy_value(test, estimated, predicted_untreated)
    report = {
        "experimental_data": "SYNTHETIC randomized trial, not real IBM Telco interventions",
        "synthetic_generator_seed": int(seed),
        "total_synthetic_customers": int(n),
        "train_n": int(len(train)),
        "heldout_n": int(len(test)),
        "treatment_randomization": "Bernoulli(0.5), independent of pretreatment features",
        "learner": "T-learner (two independent random forest classifiers)",
        "learner_features": list(FEATURES),
        "actual_effect_data_used_for_fit": False,
        "heldout_oracle_mean_true_effect": float(np.mean(true)),
        "heldout_mean_estimated_effect": float(np.mean(estimated)),
        "heldout_cate_rmse_against_known_simulator_truth": rmse,
        "heldout_cate_correlation_against_known_simulator_truth": corr,
        "randomized_ate": trial_ate,
        "synthetic_policy_value": synthetic_values,
        "limits": [
            "Oracle individual effects are available only because this data is simulated.",
            "Randomized trial outcome observations are binary and do not reveal individual counterfactuals.",
            "No randomized treatment assignments exist in the real Telco source.",
            "No learned effects from this demonstration should be applied to real Telco customers.",
            "Policy monetary figures are synthetic, not revenue or savings in the real world.",
        ],
    }
    dest = Path(output)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "uplift-v1",
                         "font.family": "DejaVu Sans",
                         "axes.spines.right": False, "axes.spines.top": False})
    diagnostic = pd.DataFrame({"estimated": estimated, "true": true})
    # Quantile based deciles, no observed outcome used in learner selection.
    diagnostic["decile"] = pd.qcut(
        diagnostic.estimated.rank(method="first", ascending=False),
        10, labels=False
    ) + 1
    grouped = diagnostic.groupby("decile").agg(
        estimated=("estimated", "mean"), true=("true", "mean"),
        count=("true", "size")
    ).reset_index()
    fig, ax = plt.subplots(figsize=(9, 4.9))
    ax.plot(grouped.decile, 100 * grouped.estimated, "o-",
            color="#477da1", label="T-learner estimated")
    ax.plot(grouped.decile, 100 * grouped.true, "s-",
            color="#49967b", label="Known synthetic oracle")
    ax.axhline(0, linestyle="--", color="#555")
    ax.set(xlabel="Predicted treatment-benefit decile (1 = highest)",
           ylabel="Churn risk reduction (percentage points)",
           title="Synthetic randomized trial: heterogeneous uplift by decile")
    ax.legend()
    fig.tight_layout()
    fig.savefig(dest / "uplift_deciles.svg", metadata={"Date": None})
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4.9))
    names = [row["policy"] for row in synthetic_values]
    vals = [row["true_synthetic_expected_net"] for row in synthetic_values]
    ax.barh(names, vals, color=["#999999", "#477da1", "#c18d4b", "#49967b"])
    ax.axvline(0, color="#555", linestyle="--")
    ax.set(xlabel="Known simulator expected incremental contribution ($)",
           title="Synthetic outcome oracle: policy value, NOT actual campaign profit")
    fig.tight_layout()
    fig.savefig(dest / "synthetic_policy_value.svg", metadata={"Date": None})
    plt.close(fig)
    md = f"""# Synthetic causal-uplift demonstration (Level 3)

This is a genuinely trained T-learner, **but it is NOT trained on the Telco
data**, which has no recorded offer assignment or retention response.
Synthetic data are generated from an explicit simulator with randomized
treatment and heterogeneous outcome probabilities.

- Synthetic train/test sizes: **{len(train):,} / {len(test):,}**.
- True average held-out simulated effect: **{np.mean(true):.2%}**.
- Estimated average held-out effect: **{np.mean(estimated):.2%}**.
- Synthetic true-CATE RMSE: **{rmse:.4f} probability points**.
- Correlation with known synthetic effect: **{corr:.3f}**.
- Randomized difference-in-churn estimate: **{trial_ate['estimated_ate']:.2%}**
  (normal approximate 95% CI
  **{trial_ate['normal_95_ci_low']:.2%} to
  {trial_ate['normal_95_ci_high']:.2%}**).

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
"""
    (dest / "interpretation.md").write_text(md)
    return report


def main():
    p = argparse.ArgumentParser(description="Independent synthetic randomized trial and T-learner")
    p.add_argument("--output", default="generated/uplift")
    p.add_argument("--n", type=int, default=6500)
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args()
    summary = run_demo(args.output, args.n, args.seed)
    print(json.dumps({
        "synthetic": True,
        "n": summary["total_synthetic_customers"],
        "ate": summary["randomized_ate"],
        "cate_rmse": summary["heldout_cate_rmse_against_known_simulator_truth"],
        "policy_value": summary["synthetic_policy_value"],
    }, indent=2))


if __name__ == "__main__":
    main()
