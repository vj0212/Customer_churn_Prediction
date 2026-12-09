"""Exact additive explanations of the selected logistic churn pipeline.

Contributions are model-internal LOG-ODDS components, not probabilities,
SHAP values, causal drivers, or intervention effects.
"""
import argparse
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit

from churn_platform.data import load_data
from churn_platform.mart import SOURCE


def linear_contributions(model, raw_rows):
    """Return mathematically exact contribution matrices for a fitted LR pipeline."""
    if not isinstance(raw_rows, pd.DataFrame) or raw_rows.empty:
        raise ValueError("Provide a non-empty raw-input DataFrame")
    required = {"features", "preprocessing", "classifier"}
    if not required.issubset(model.named_steps):
        raise ValueError("Expected the validated feature / preprocessing / classifier pipeline")
    classifier = model.named_steps["classifier"]
    if type(classifier).__name__ != "LogisticRegression":
        raise ValueError("Exact linear log-odds decomposition requires LogisticRegression")
    if classifier.coef_.shape[0] != 1 or list(classifier.classes_) != [0, 1]:
        raise ValueError("Only the binary churn model with class 1 = churn is supported")
    feature_stage = model.named_steps["features"]
    engineered = (raw_rows if feature_stage == "passthrough"
                  else feature_stage.transform(raw_rows))
    transformed = model.named_steps["preprocessing"].transform(engineered)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    transformed = np.asarray(transformed, dtype=float)
    names = list(model.named_steps["preprocessing"].get_feature_names_out())
    coefficient = np.asarray(classifier.coef_[0], dtype=float)
    if transformed.shape[1] != len(coefficient) or len(coefficient) != len(names):
        raise AssertionError("Transformed columns and fitted coefficients misaligned")
    contributions = transformed * coefficient[None, :]
    intercept = float(classifier.intercept_[0])
    log_odds = intercept + contributions.sum(axis=1)
    direct_log_odds = np.asarray(model.decision_function(raw_rows), dtype=float)
    probabilities = np.asarray(model.predict_proba(raw_rows)[:, 1], dtype=float)
    np.testing.assert_allclose(log_odds, direct_log_odds, rtol=1e-12, atol=1e-10)
    np.testing.assert_allclose(expit(log_odds), probabilities, rtol=1e-12, atol=1e-12)
    if not np.all(np.isfinite(contributions)):
        raise ValueError("Non-finite model contributions")
    return {
        "feature_names": names, "contributions": contributions,
        "baseline_log_odds": intercept, "log_odds": log_odds,
        "probabilities": probabilities,
    }


def explain_rows(model, raw_rows, top_n=5):
    """Explain individual model scores; withheld small contributions are reconciled."""
    if not isinstance(top_n, int) or not 1 <= top_n <= 20:
        raise ValueError("top_n must be an integer between 1 and 20")
    values = linear_contributions(model, raw_rows)
    responses = []
    for i, contributions in enumerate(values["contributions"]):
        ups = sorted(
            [(name, float(effect)) for name, effect in
             zip(values["feature_names"], contributions) if effect > 1e-12],
            key=lambda v: (-v[1], v[0])
        )[:top_n]
        downs = sorted(
            [(name, float(effect)) for name, effect in
             zip(values["feature_names"], contributions) if effect < -1e-12],
            key=lambda v: (v[1], v[0])
        )[:top_n]
        displayed = sum(x[1] for x in ups + downs)
        remainder = float(contributions.sum() - displayed)
        p = float(values["probabilities"][i])
        log_odds = float(values["log_odds"][i])
        assert np.isclose(
            values["baseline_log_odds"] + displayed + remainder,
            log_odds, rtol=1e-12, atol=1e-10
        )
        responses.append({
            "churn_probability": p,
            "model_log_odds": log_odds,
            "baseline_log_odds": values["baseline_log_odds"],
            "top_risk_increasing": [
                {"transformed_feature": n, "log_odds_contribution": v}
                for n, v in ups
            ],
            "top_risk_decreasing": [
                {"transformed_feature": n, "log_odds_contribution": v}
                for n, v in downs
            ],
            "other_feature_log_odds_contribution": remainder,
            "interpretation": (
                "Additive fitted-model log-odds explanation, NOT an effect of "
                "changing the customer's attributes or taking a retention action."
            ),
        })
    return responses


def build_explanation_report(
    source=SOURCE, predictions="retention_targeting.csv",
    model_path="best_churn_model.pkl", output="generated/explanations",
):
    """Audit all untouched holdout scores; create reproducible analysis and SVGs."""
    original = load_data(source)
    if original.customerID.duplicated().any():
        raise ValueError("Duplicate source customer IDs")
    scored = pd.read_csv(predictions)
    if len(scored) == 0 or not scored.customerID.is_unique:
        raise ValueError("Holdout predictions must have unique, nonempty IDs")
    if not scored.customerID.isin(original.customerID).all() or len(scored) >= len(original):
        raise ValueError("Explanations must use a valid, proper held-out customer subset")
    model = joblib.load(model_path)  # Local, trusted model artifact only.
    raw = original.set_index("customerID").loc[scored.customerID]
    raw = raw.drop(columns=["Churn"]).reset_index(drop=True)
    values = linear_contributions(model, raw)
    expected = scored.churn_probability.to_numpy(dtype=float)
    np.testing.assert_allclose(values["probabilities"], expected, atol=1e-12, rtol=1e-10)
    errors = np.abs(values["probabilities"] - expected)
    score_magnitude = np.abs(values["contributions"]).mean(axis=0)
    signed_average = values["contributions"].mean(axis=0)
    indices = sorted(
        range(len(values["feature_names"])),
        key=lambda index: (-score_magnitude[index], values["feature_names"][index])
    )
    importance = [{
        "transformed_feature": values["feature_names"][j],
        "mean_absolute_log_odds_contribution": float(score_magnitude[j]),
        "mean_signed_log_odds_contribution": float(signed_average[j]),
    } for j in indices]
    # A *representative illustration* by fixed top-risk rank. No labels used.
    order = np.lexsort((scored.customerID.astype(str).to_numpy(),
                        -values["probabilities"]))
    example_idx = int(order[0])
    example = explain_rows(model, raw.iloc[[example_idx]], top_n=6)[0]
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9,
        "svg.fonttype": "none", "svg.hashsalt": "churn-explanations-v1",
        "axes.spines.right": False, "axes.spines.top": False,
        "figure.facecolor": "white",
    })
    top = importance[:12][::-1]
    fig, ax = plt.subplots(figsize=(10, 6.3))
    ax.barh(
        [row["transformed_feature"] for row in top],
        [row["mean_absolute_log_odds_contribution"] for row in top],
        color="#427c9d",
    )
    ax.set_xlabel("Mean absolute model contribution to log-odds (holdout)")
    ax.set_title("Global model explanations: magnitude, not causal importance")
    fig.tight_layout()
    fig.savefig(out / "global_log_odds.svg", format="svg",
                metadata={"Date": None, "Creator": "churn_platform.explanations"})
    plt.close(fig)

    signed = (example["top_risk_increasing"] +
              example["top_risk_decreasing"])
    signed.sort(key=lambda x: x["log_odds_contribution"])
    fig, ax = plt.subplots(figsize=(10, 6.3))
    effects = [x["log_odds_contribution"] for x in signed]
    ax.barh(
        [x["transformed_feature"] for x in signed], effects,
        color=["#bb5960" if x >= 0 else "#4b9988" for x in effects],
    )
    ax.axvline(0, color="black", linewidth=.8)
    ax.set_xlabel("Signed contribution to fitted model log-odds")
    ax.set_title(
        f"Highest-risk holdout case (anonymized): model score = "
        f"{example['churn_probability']:.3f}"
    )
    fig.tight_layout()
    fig.savefig(out / "example_log_odds.svg", format="svg",
                metadata={"Date": None, "Creator": "churn_platform.explanations"})
    plt.close(fig)

    summary = {
        "model": "LogisticRegression",
        "sample_scope": "1409 held-out scored customers; NEVER used to refit or select the model",
        "holdout_rows_explained": int(len(raw)),
        "fitted_baseline_log_odds": values["baseline_log_odds"],
        "maximum_saved_score_discrepancy": float(errors.max()),
        "top_global_contributions": importance[:15],
        "highest_risk_case_anonymized": example,
        "figures": ["global_log_odds.svg", "example_log_odds.svg"],
        "claim_boundaries": [
            "Transformed-feature log-odds contributions sum to the fitted model score.",
            "These are not SHAP values, causal explanations, treatment effects or intervention recommendations.",
            "Holdout was used only for descriptive diagnostics, not for fitting or policy selection.",
            "Input features may correlate with protected attributes: explanations must not justify discriminatory retention targeting.",
        ],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    example_ups = example["top_risk_increasing"][:3]
    ups_text = ", ".join(
        f"`{x['transformed_feature']}` ({x['log_odds_contribution']:+.3f})"
        for x in example_ups
    )
    top_text = ", ".join(
        f"`{x['transformed_feature']}` "
        f"({x['mean_absolute_log_odds_contribution']:.3f})"
        for x in importance[:3]
    )
    interpretation = f"""# Batch 8 — Explaining the retention risk scorer

This report supports the [single project problem statement](../problem_statement.md):
score customer churn risk, understand fitted-model reasoning, and prioritize
limited review capacity. The original churn classifier is **not retrained**.

## Global log-odds attribution

![Mean absolute holdout contributions](global_log_odds.svg)

Across {len(raw):,} untouched holdout records, the largest mean
absolute **transformed-feature contributions to model log-odds**
are {top_text}. Magnitude shows model dependence on a feature's encoded
signal and its distribution, **not** an effect of manipulating that feature.
These are direct Logistic Regression terms after preprocessing, **not SHAP**.

## Individual risk explanation

![Anonymized highest-risk case](example_log_odds.svg)

The anonymized highest-scoring holdout case had model score
**{example['churn_probability']:.4f}**, model log-odds
**{example['model_log_odds']:.4f}**, and fitted-model intercept
**{example['baseline_log_odds']:.4f}**.
Largest risk-increasing terms were {ups_text} (log-odds units).
The displayed positive and negative terms, plus the remaining contributions
and intercept, reconstruct the exact model log-odds, and the logistic transform
reconstructs the probability. The chart omits the real customer identifier.

Maximum discrepancy between fitted-pipeline scores and the validated
holdout prediction export: **{float(errors.max()):.3g}**.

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
"""
    (out / "interpretation.md").write_text(interpretation)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Explain the audited logistic churn model")
    parser.add_argument("--data", default=str(SOURCE))
    parser.add_argument("--predictions", default="retention_targeting.csv")
    parser.add_argument("--model", default="best_churn_model.pkl")
    parser.add_argument("--output", default="generated/explanations")
    args = parser.parse_args()
    report = build_explanation_report(args.data, args.predictions, args.model, args.output)
    print(json.dumps({
        "holdout_rows_explained": report["holdout_rows_explained"],
        "maximum_saved_score_discrepancy": report["maximum_saved_score_discrepancy"],
        "top_global_contributions": report["top_global_contributions"][:5],
        "example_probability": report["highest_risk_case_anonymized"]["churn_probability"],
    }, indent=2))


if __name__ == "__main__":
    main()
