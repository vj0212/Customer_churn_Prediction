"""Operational readiness checks for *cross-sectional* Telco churn scoring.

Compare original development vs holdout input distributions and inspect
observed subgroup metrics on untouched holdout. This is NOT production drift,
not a temporal experiment, and subgroup differences are NOT causal effects.
"""
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from churn_platform.data import load_data
from churn_platform.mart import SOURCE
from churn_platform.release import create_manifest

CATEGORICAL_MONITORS = ("Contract", "InternetService", "PaymentMethod")
NUMERIC_MONITORS = ("tenure", "MonthlyCharges")
SUBGROUPS = ("gender", "SeniorCitizen", "Contract")
MIN_GROUP_N = 50
MIN_GROUP_POSITIVES = 20
# Operational review heuristics; these are NOT statistically proven alarm
# thresholds or evidence of a change over time.
PSI_REVIEW = 0.20
TVD_REVIEW = 0.10


def numeric_psi(reference, candidate, bins=10):
    """Equal-frequency reference bins; monotonic population stability index."""
    a = np.asarray(reference, dtype=float)
    b = np.asarray(candidate, dtype=float)
    if not len(a) or not len(b) or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("PSI requires nonempty finite numeric inputs")
    if bins < 2:
        raise ValueError("PSI bins must be >=2")
    cuts = np.unique(np.quantile(a, np.linspace(0, 1, bins + 1)[1:-1]))
    hist_a = np.histogram(a, bins=np.r_[-np.inf, cuts, np.inf])[0]
    hist_b = np.histogram(b, bins=np.r_[-np.inf, cuts, np.inf])[0]
    # Add a symmetric pseudocount before normalizing to prevent log(0).
    p = (hist_a + .5) / (len(a) + .5 * len(hist_a))
    q = (hist_b + .5) / (len(b) + .5 * len(hist_b))
    return float(np.sum((q - p) * np.log(q / p)))


def categorical_tvd(reference, candidate):
    """Total variation between empirical category frequencies (0 to 1)."""
    a, b = pd.Series(reference), pd.Series(candidate)
    if a.empty or b.empty:
        raise ValueError("Categorical TVD requires nonempty inputs")
    pa = a.fillna("<MISSING>").astype(str).value_counts(normalize=True)
    pb = b.fillna("<MISSING>").astype(str).value_counts(normalize=True)
    keys = pa.index.union(pb.index)
    return float(.5 * (pa.reindex(keys, fill_value=0) -
                       pb.reindex(keys, fill_value=0)).abs().sum())


def distribution_report(reference, candidate):
    """Input-only checks: no outcome labels, fitted thresholds or tuning."""
    if len(reference) < 20 or len(candidate) < 20:
        raise ValueError("At least 20 samples required per distribution")
    metrics = {}
    for name in NUMERIC_MONITORS:
        value = numeric_psi(reference[name], candidate[name])
        metrics[name] = {"metric": "PSI", "value": value,
                         "review": value > PSI_REVIEW}
    for name in CATEGORICAL_MONITORS:
        value = categorical_tvd(reference[name], candidate[name])
        metrics[name] = {"metric": "total_variation", "value": value,
                         "review": value > TVD_REVIEW}
    return metrics


def subgroup_report(y, probabilities, frame, threshold, min_n=MIN_GROUP_N,
                    min_positives=MIN_GROUP_POSITIVES):
    """Group-level diagnostics with low-support metrics explicitly suppressed."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    if len(y) != len(frame) or len(y) != len(p) or not len(y):
        raise ValueError("Group analysis requires aligned, nonempty rows")
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Invalid subgroup scores")
    if not 0 < threshold <= 1:
        raise ValueError("Invalid decision threshold")
    out = {}
    for column in SUBGROUPS:
        groups = {}
        for label, row_indices in frame.groupby(column, dropna=False, observed=True).indices.items():
            index = np.asarray(row_indices, dtype=int)
            group_y, group_p = y[index], p[index]
            positives = int(group_y.sum())
            n = int(len(index))
            eligible = n >= min_n and positives >= min_positives
            preds = group_p >= threshold
            groups[str(label)] = {
                "n": n,
                "observed_churners": positives,
                "observed_prevalence": float(group_y.mean()) if n >= min_n else None,
                "precision": float(precision_score(group_y, preds, zero_division=0)) if eligible else None,
                "recall": float(recall_score(group_y, preds, zero_division=0)) if eligible else None,
                "average_precision": float(average_precision_score(group_y, group_p)) if eligible else None,
                "suppressed_insufficient_support": not eligible,
            }
        out[column] = groups
    return out


def _source_split(source):
    """Mirror the immutable modelling split; never alter the model training."""
    df = load_data(source)
    if df.customerID.duplicated().any() or df.Churn.isna().any():
        raise ValueError("Invalid source IDs or churn labels")
    train, holdout = train_test_split(
        df, stratify=df.Churn, test_size=.2, random_state=42
    )
    return train, holdout


def audit_monitoring(source=SOURCE, predictions="retention_targeting.csv",
                     decision="decision_results.json", candidate=None):
    train, holdout = _source_split(source)
    if candidate is None:
        # Same original snapshot split; this does NOT imply temporal drift.
        compare = holdout
        scope = "development-versus-holdout split of SAME dataset; not production drift"
    else:
        # For a separate unlabeled batch, never demand or log an outcome.
        compare = pd.read_csv(candidate)
        required = {"customerID", *CATEGORICAL_MONITORS, *NUMERIC_MONITORS}
        if "Churn" in compare or not required.issubset(compare.columns):
            raise ValueError("Candidate must have required monitoring features and no outcome labels")
        if not compare.customerID.is_unique or compare.customerID.isna().any():
            raise ValueError("Duplicate or missing customer ID in candidate")
        scope = "unlabeled candidate batch versus historical development reference"
    inputs = distribution_report(train, compare)
    result = {
        "scope": scope,
        "development_reference_rows": int(len(train)),
        "candidate_rows": int(len(compare)),
        "input_distribution_checks": inputs,
        "review_required": any(v["review"] for v in inputs.values()),
        "metric_support": {"min_group_n": MIN_GROUP_N,
                           "min_observed_churners": MIN_GROUP_POSITIVES},
        "alert_policy": {
            "PSI_review_above": PSI_REVIEW, "TVD_review_above": TVD_REVIEW,
            "meaning": "Heuristic for manual investigation, not proof of drift or automatic retraining.",
        },
        "limitations": (
            "This static dataset cannot demonstrate time-based production drift, "
            "treatment effects or post-outreach performance."
        ),
    }
    if candidate is None:
        ranked = pd.read_csv(predictions)
        if len(ranked) != len(holdout) or not ranked.customerID.is_unique:
            raise ValueError("Predictions must represent all and only holdout customers")
        if set(ranked.customerID) != set(holdout.customerID):
            raise ValueError("Prediction IDs differ from fixed holdout")
        ordered = holdout.set_index("customerID").loc[ranked.customerID]
        d = json.loads(Path(decision).read_text())
        if d["methodology"]["holdout_used_for_selection"] is not False:
            raise ValueError("Invalid threshold selection provenance")
        threshold = float(d["development_threshold_selection"]["threshold"])
        groups = subgroup_report(ordered.Churn.to_numpy(dtype=int),
                                 ranked.churn_probability.to_numpy(float),
                                 ordered.reset_index(drop=True),
                                 threshold)
        result["holdout_rows"] = int(len(ordered))
        result["threshold"] = threshold
        result["subgroups"] = groups
    return result


def create_monitoring_report(source=SOURCE, predictions="retention_targeting.csv",
                             candidate=None, output="generated/monitoring"):
    result = audit_monitoring(source, predictions, candidate=candidate)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    plt.rcParams.update({
        "svg.fonttype": "none", "svg.hashsalt": "churn-monitoring-v1",
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    metrics = result["input_distribution_checks"]
    names = list(metrics)
    vals = [metrics[n]["value"] for n in names]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    # PSI and TVD have different scales/interpretations: show separately.
    for i, metric in enumerate(("PSI", "total_variation")):
        x = [n for n in names if metrics[n]["metric"] == metric]
        y = [metrics[n]["value"] for n in x]
        if not len(x):
            continue
        # Use a separate subplot to avoid falsely comparing heterogeneous metrics.
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, metric, threshold, label in [
        (axes[0], "PSI", PSI_REVIEW, "PSI (numeric)"),
        (axes[1], "total_variation", TVD_REVIEW, "TVD (categorical)"),
    ]:
        x = [n for n in names if metrics[n]["metric"] == metric]
        y = [metrics[n]["value"] for n in x]
        ax.barh(x, y, color=["#ae5d61" if v > threshold else "#4d907d" for v in y])
        ax.axvline(threshold, color="#b66c43", linestyle="--",
                   label=f"Review heuristic {threshold:.2f}")
        ax.set_xlabel(label)
        ax.set_xlim(0, max(threshold*1.5, max(y, default=0)*1.2))
        ax.legend(fontsize=8)
    fig.suptitle("Input-distribution sanity check (NOT historical production drift)")
    fig.tight_layout()
    fig.savefig(out / "input_distributions.svg", format="svg",
                metadata={"Date": None, "Creator": "churn_platform.monitoring"})
    plt.close(fig)

    if "subgroups" in result:
        # Plot recall where support is sufficient; show counts in labels.
        groups = result["subgroups"]
        entries = []
        for dimension, values in groups.items():
            for label, stats in values.items():
                if stats["recall"] is not None:
                    entries.append((dimension + ": " + label + f" (n={stats['n']})",
                                    stats["recall"]))
        if not entries:
            raise AssertionError("No supportable subgroup diagnostics")
        fig, ax = plt.subplots(figsize=(11, 6))
        ax.barh([x[0] for x in entries], [100*x[1] for x in entries],
                color="#4d819f")
        ax.set_xlim(0, 100)
        ax.set_xlabel("Recall of observed churners (%)")
        ax.set_title("Holdout subgroup recall at preselected threshold (diagnostic only)")
        fig.tight_layout()
        fig.savefig(out / "subgroup_recall.svg", format="svg",
                    metadata={"Date": None, "Creator": "churn_platform.monitoring"})
        plt.close(fig)

    important = ", ".join(
        f"{name}: {spec['value']:.4f} ({spec['metric']})"
        for name, spec in metrics.items()
    )
    if candidate is None:
        subgroup_notes = []
        for dimension, vals in result["subgroups"].items():
            for label, stats in vals.items():
                rec = "suppressed (limited support)" if stats["recall"] is None else f"{stats['recall']:.1%}"
                subgroup_notes.append(
                    f"| {dimension} | {label} | {stats['n']} | "
                    f"{stats['observed_churners']} | {rec} |"
                )
        subgroup_text = (
            "\n## Group-level holdout diagnostics\n\n"
            "![Subgroup recall](subgroup_recall.svg)\n\n"
            "| Group | Value | n | Observed churners | Recall |\n"
            "|---|---|---:|---:|---:|\n" +
            "\n".join(subgroup_notes) + "\n"
        )
    else:
        subgroup_text = (
            "\nNo outcome labels are available for the external candidate. "
            "No precision, recall, or other label-dependent metric is computed.\n"
        )
    commentary = f"""# Batch 9 — Monitoring, governance and release integrity

**Purpose:** Identify questionable scoring inputs, publish conservative
subgroup diagnostics and refuse mismatched model artifacts. This supports the
[canonical retention decision problem](../problem_statement.md).

## Input-distribution checks

![Numeric PSI and categorical total variation](input_distributions.svg)

**Scope:** {result['scope']}.
Reference rows: **{result['development_reference_rows']:,}**;
comparison rows: **{result['candidate_rows']:,}**.

Computed values: {important}.

PSI uses quantile bins from the reference and pseudocount smoothing; total
variation is half the sum of absolute category-proportion differences.
Heuristic review thresholds: PSI above {PSI_REVIEW}, categorical TVD above
{TVD_REVIEW}. These are *manual investigation prompts*, not statistical drift
proof, production change detection, or automatically selected thresholds.
{('At least one review heuristic was exceeded.' if result['review_required']
else 'No review heuristic was exceeded in this snapshot comparison.')}

{subgroup_text}

Metrics use the **fixed 0.8/0.2 stratified split**. No subgroup labels were
used to train, tune, reweight or select the model. Suppress group precision,
recall and Average Precision when fewer than {MIN_GROUP_N} people or
{MIN_GROUP_POSITIVES} observed churners are present. These diagnostics do
not establish equal treatment, causality, or fairness guarantees.

## Release gate

The `churn-release` command creates a local manifest after comparing the
selected estimator, split sizes, holdout metrics and confusion matrix against
the **existing numerical regression fixture**. It binds the three scoring
artifacts (joblib model, evaluation report, decision report) by SHA-256.
The FastAPI lifespan verifies the manifest before unpickling joblib and
refuses missing/tampered/mismatched artifacts. This is a *local integrity and
regression check*, NOT a signed attestation, deployment approval, or
generalization guarantee. Models that differ from the existing validated
benchmark require an explicitly reviewed update to the regression fixture.

No raw customer IDs, personal-level outcomes, model input rows or individual
protected attributes are persisted in monitoring summaries or charts.
Authenticated service access, actual production telemetry, performance
over time and campaign outcomes remain future work.

## Reproduction

```bash
churn-train
churn-monitor
churn-release
python tests/assert_governance.py
```
"""
    (out / "interpretation.md").write_text(commentary)
    return result


def main():
    parser = argparse.ArgumentParser(description="Cross-sectional input and subgroup audit")
    parser.add_argument("--source", default=str(SOURCE))
    parser.add_argument("--predictions", default="retention_targeting.csv")
    parser.add_argument("--candidate", default=None,
                        help="Optional unlabeled candidate CSV; disables subgroup outcome metrics")
    parser.add_argument("--output", default="generated/monitoring")
    args = parser.parse_args()
    report = create_monitoring_report(args.source, args.predictions,
                                      args.candidate, args.output)
    print(json.dumps(report, indent=2))


def release_main():
    parser = argparse.ArgumentParser(description="Create a locally attested release after benchmark checks")
    parser.add_argument("--model", default="best_churn_model.pkl")
    parser.add_argument("--evaluation", default="evaluation_results.json")
    parser.add_argument("--decision", default="decision_results.json")
    parser.add_argument("--output", default="release_manifest.json")
    args = parser.parse_args()
    result = create_manifest(model_path=args.model, evaluation_path=args.evaluation,
                             decision_path=args.decision, output=args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
