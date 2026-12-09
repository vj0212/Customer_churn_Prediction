"""Reproducible SVG analytics gallery covering previous and current batches."""
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from churn_platform.data import load_data
from churn_platform.mart import SOURCE
from churn_platform.value import analyze_value

FIGURES = (
    "contract_churn", "tenure_churn", "cross_validation",
    "precision_recall", "retention_policy", "top_k_lift",
    "score_reliability", "value_prioritization",
)


def _save(fig, directory, name):
    fig.tight_layout()
    fig.savefig(directory / (name + ".svg"), format="svg",
                metadata={"Date": None, "Creator": "churn_platform.reporting"})
    plt.close(fig)


def create_gallery(source=SOURCE, predictions="retention_targeting.csv",
                   evaluation="evaluation_results.json",
                   decision="decision_results.json",
                   directory="generated/figures"):
    """No test-label tuning: the gallery is descriptive of evaluated outputs."""
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "svg.fonttype": "none", "svg.hashsalt": "churn-gallery-v1",
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "figure.facecolor": "white", "axes.facecolor": "white",
    })
    data = load_data(source)
    predictions_df = pd.read_csv(predictions)
    joined = data.set_index("customerID").loc[predictions_df.customerID]
    y = joined.Churn.to_numpy(dtype=int)
    p = predictions_df.churn_probability.to_numpy(dtype=float)
    evaluation_data = json.loads(Path(evaluation).read_text())
    decisions = json.loads(Path(decision).read_text())
    value = analyze_value(source, predictions)

    contract_names = ["Month-to-month", "One year", "Two year"]
    contract = value["by_contract"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    observed = [100 * contract[name]["observed_churn_rate"] for name in contract_names]
    bars = ax.bar(contract_names, observed, color=["#bd5154", "#487aa4", "#4b9685"])
    ax.set_ylabel("Observed churn (%)")
    ax.set_ylim(0, 55)
    ax.set_title("Churn prevalence by contract (full source snapshot)")
    for bar, name, rate in zip(bars, contract_names, observed):
        ax.text(bar.get_x()+bar.get_width()/2, rate+1.1,
                f"{rate:.1f}%  (n={contract[name]['customers']:,})",
                ha="center", fontsize=9)
    _save(fig, out, "contract_churn")

    tenure = value["by_tenure"]
    tenure_names = ["New (0-6)", "Mid (7-24)", "Loyal (25+)"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    tenure_rate = [100 * tenure[name]["observed_churn_rate"] for name in tenure_names]
    bars = ax.bar(tenure_names, tenure_rate, color=["#bd5154", "#c48a4b", "#4b9685"])
    ax.set_ylim(0, 65)
    ax.set_ylabel("Observed churn (%)")
    ax.set_title("Churn prevalence by current tenure (not a survival curve)")
    for bar, name, rate in zip(bars, tenure_names, tenure_rate):
        ax.text(bar.get_x()+bar.get_width()/2, rate+1,
                f"{rate:.1f}%  (n={tenure[name]['customers']:,})",
                ha="center", fontsize=9)
    _save(fig, out, "tenure_churn")

    cv = evaluation_data["development_cv_average_precision"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    names = list(cv)
    vals = [cv[name] for name in names]
    bars = ax.barh(names, vals, color=["#487aa4", "#8c96aa", "#4b9685"])
    ax.invert_yaxis()
    ax.set_xlim(0, 0.8)
    ax.set_xlabel("5-fold development CV Average Precision")
    ax.set_title("Model selection on development data only")
    for bar, v in zip(bars, vals):
        ax.text(v + .012, bar.get_y()+bar.get_height()/2,
                f"{v:.4f}", va="center")
    _save(fig, out, "cross_validation")

    precision, recall, _ = precision_recall_curve(y, p)
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.plot(recall, precision, color="#487aa4", linewidth=2,
            label=f"Holdout AP = {evaluation_data['test_metrics']['average_precision']:.4f}")
    ax.axhline(y.mean(), color="#bd5154", linestyle="--",
               label=f"Churn prevalence = {y.mean():.3f}")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Held-out precision–recall curve")
    ax.legend(loc="upper right")
    _save(fig, out, "precision_recall")

    default = decisions["holdout_default_decision"]
    tuned = decisions["holdout_development_selected_decision"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(2)
    w = .34
    ax.bar(x-w/2, [100*default["precision"],100*tuned["precision"]],
           width=w, label="Precision", color="#487aa4")
    ax.bar(x+w/2, [100*default["recall"],100*tuned["recall"]],
           width=w, label="Recall", color="#bd5154")
    ax.set_xticks(x, [
        f"Default 0.50\\n{default['targeted_customers']:,} targeted",
        f"Dev-selected {tuned['threshold']:.3f}\\n{tuned['targeted_customers']:,} targeted"
    ])
    ax.set_ylabel("Observed holdout performance (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Retention threshold: more recall, lower precision")
    ax.legend()
    _save(fig, out, "retention_policy")

    topk = decisions["holdout_top_k"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ks = list(topk)
    lifts = [topk[k]["lift_at_k"] for k in ks]
    bars = ax.bar([f"Top {k}%" for k in ks], lifts, color="#4b9685")
    ax.axhline(1, linestyle="--", color="#bd5154", label="Random targeting = 1×")
    ax.set_ylabel("Lift relative to observed holdout prevalence")
    ax.set_title("Ranking lift at fixed campaign capacity")
    ax.set_ylim(0, max(lifts) * 1.25)
    for bar, lift in zip(bars, lifts):
        ax.text(bar.get_x()+bar.get_width()/2, lift+.06, f"{lift:.2f}×", ha="center")
    ax.legend(loc="upper right")
    _save(fig, out, "top_k_lift")

    bins = np.linspace(0, 1, 11)
    # [0, .1), ..., [.9, 1] and preserve exact interval semantics.
    indices = np.minimum((p * 10).astype(int), 9)
    reliability = []
    for i in range(10):
        mask = indices == i
        if np.any(mask):
            reliability.append({
                "bin": i,
                "count": int(mask.sum()),
                "mean_score": float(p[mask].mean()),
                "observed_churn_rate": float(y[mask].mean()),
            })
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot([0, 1], [0, 1], "--", color="#8d99a6", label="Perfect calibration")
    ax.plot([item["mean_score"] for item in reliability],
            [item["observed_churn_rate"] for item in reliability],
            "o-", color="#bd5154", label="Holdout reliability bins")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Mean predicted churn score")
    ax.set_ylabel("Observed churn fraction")
    ax.set_title("Reliability diagnostic (scores NOT recalibrated)")
    ax.legend(loc="upper left")
    _save(fig, out, "score_reliability")

    top = value["top_k"]
    fractions = ["5", "10", "20"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    x = np.arange(len(fractions))
    w = .34
    for ax, metric, ylabel, title in [
        (axes[0], "observed_churners", "Observed churners", "Captured churners"),
        (axes[1], "observed_churn_monthly_charge_sum",
         "Sum of monthly charges (source units)", "Charges attached to observed churners"),
    ]:
        risk = [top[k]["risk"][metric] for k in fractions]
        weighted = [top[k]["risk_times_monthly_charge"][metric] for k in fractions]
        ax.bar(x-w/2, risk, width=w, color="#487aa4", label="Risk-only")
        ax.bar(x+w/2, weighted, width=w, color="#4b9685",
               label="Risk × MonthlyCharges")
        ax.set_xticks(x, [f"Top {k}%" for k in fractions])
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=8)
    fig.suptitle("Retrospective holdout targeting comparison — NOT realized savings")
    _save(fig, out, "value_prioritization")

    summary = {
        "model": {
            "selected_model": evaluation_data["selected_model"],
            "cv_average_precision": cv,
            "holdout_average_precision": float(
                evaluation_data["test_metrics"]["average_precision"]
            ),
            "holdout_churn_prevalence": float(y.mean()),
        },
        "retention": {
            "default": default,
            "development_selected": tuned,
            "top_k": topk,
        },
        "value": value,
        "reliability_bins": reliability,
        "figure_names": list(FIGURES),
        "source_scope": "Contract/tenure: entire observed snapshot; model/targeting: untouched holdout",
        "caveats": [
            "Observed churn prevalence is not a survival estimate.",
            "MonthlyCharges times churn score is an uncalibrated prioritization index, not expected revenue loss.",
            "No treatment response or recoverable revenue is observed.",
            "Holdout policies are descriptive comparisons, not tuned against holdout labels.",
        ],
    }
    (out / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    month = contract["Month-to-month"]
    two = contract["Two year"]
    left = top["10"]["risk"]
    right = top["10"]["risk_times_monthly_charge"]
    markdown = f"""# Interpretable churn and retention graphics

All eight SVGs are produced by `python -m churn_platform.reporting`
from the real dataset and the frozen validated model outputs, with no chart-only
fictitious metrics. `metrics.json` contains the full numerical provenance.

## Customer snapshot context

![Contract churn](contract_churn.svg)

**Contract:** month-to-month customers show {month['observed_churn_rate']:.1%}
observed churn ({month['observed_churners']:,}/{month['customers']:,});
two-year customers show {two['observed_churn_rate']:.1%}
({two['observed_churners']:,}/{two['customers']:,}).
These are associations, not causal effects of changing contracts.

![Tenure churn](tenure_churn.svg)

**Tenure:** New (0–6 months) is {tenure['New (0-6)']['observed_churn_rate']:.1%};
Loyal (25+) is {tenure['Loyal (25+)']['observed_churn_rate']:.1%}.
This is NOT a Kaplan–Meier survival curve: cancellation times and cohorts
are unavailable.

## Models and retention performance (held-out records)

![Cross validation](cross_validation.svg)

**Model selection:** {evaluation_data['selected_model']} achieved
{cv[evaluation_data['selected_model']]:.4f} development CV Average Precision.
These are five-fold scores, not holdout results.

![Precision recall](precision_recall.svg)

**Held-out ranking:** Average Precision
{evaluation_data['test_metrics']['average_precision']:.4f}; baseline
prevalence {y.mean():.1%} ({int(y.sum()):,}/{len(y):,}).

![Retention policy](retention_policy.svg)

**Policy:** default threshold 0.50 targeted {default['targeted_customers']:,}
customers with recall {default['recall']:.1%}, precision {default['precision']:.1%}.
The development-selected threshold {tuned['threshold']:.4f} targeted
{tuned['targeted_customers']:,}, with recall {tuned['recall']:.1%} and
precision {tuned['precision']:.1%}. F2 threshold tuning used development
out-of-fold predictions, never these holdout labels.

![Top-k lift](top_k_lift.svg)

**Campaign capacity:** at top 10%, lift is {topk['10']['lift_at_k']:.2f}×,
with {topk['10']['observed_churners']:,}
observed churners among {topk['10']['targeted_customers']:,} contacts.
Lift is measured against the holdout churn prevalence, not ROI.

![Reliability](score_reliability.svg)

**Score quality:** held-out Brier score
{decisions['holdout_probability_diagnostics']['brier_score']:.4f}.
The plot diagnoses probability reliability; no calibration was fitted.

## Customer-value prioritization (new Batch 7)

![Value prioritization](value_prioritization.svg)

**10% campaign capacity:** risk-only prioritization contacts
{left['targeted_customers']} and captures {left['observed_churners']} historically
churned customers (monthly-charge sum {left['observed_churn_monthly_charge_sum']:,.2f});
risk × MonthlyCharges contacts {right['targeted_customers']} and captures
{right['observed_churners']} (monthly-charge sum
{right['observed_churn_monthly_charge_sum']:,.2f}).

These are **retrospective descriptive comparisons on the untouched holdout**.
The policies were defined in advance, not selected for deployment based on
which won on test labels. The charge-weighted score is NOT calibrated
expected loss, CLV, or causal retention uplift. The dataset has one customer
snapshot, not cancellation timestamps, interventions, or monthly ledgers.

## Rebuild locally

```bash
churn-train
python -m churn_platform.value
python -m churn_platform.reporting --output generated/figures
```

The generated SVGs and numeric metadata are also published as CI artifacts.
The figures checked into `docs/figures/` are validated against the generated
source-of-truth images in CI.
"""
    (out / "interpretation.md").write_text(markdown)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Generate verified analytics figure gallery")
    parser.add_argument("--data", default=str(SOURCE))
    parser.add_argument("--predictions", default="retention_targeting.csv")
    parser.add_argument("--output", default="generated/figures")
    args = parser.parse_args()
    summary = create_gallery(source=args.data, predictions=args.predictions, directory=args.output)
    print(json.dumps({
        "figures": summary["figure_names"],
        "value_top_10_percent": summary["value"]["top_k"]["10"],
        "holdout_average_precision": summary["model"]["holdout_average_precision"],
        "source_customers": summary["value"]["source_customers"],
        "holdout_customers": summary["value"]["holdout_customers"],
    }, indent=2))


if __name__ == "__main__":
    main()
