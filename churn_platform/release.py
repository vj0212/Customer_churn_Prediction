"""Trusted-local model release integrity AND independent score verification.

SHA-256 hashes bind artifacts to a manifest but do not authenticate their author.
The independent committed golden prediction challenge and a frozen holdout
metric comparison ensure the fitted estimator actually matches its reports.
Joblib deserialization always requires a trusted local source. This is NOT a
signed release, production model registry or security boundary for pickle.
"""
import hashlib
import json
import math
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
BASELINE = ROOT / "tests/fixtures/batch01_reference.json"
CHALLENGE = ROOT / "tests/fixtures/release_reference.json"
MUST_MATCH = ("selected_model", "train_rows", "test_rows", "selected_parameters")
METRIC_KEYS = ("accuracy", "average_precision", "precision", "recall")


def checksum(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for part in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(part)
    return digest.hexdigest()


def _validate_reports(evaluation, decision, reference):
    for name in MUST_MATCH:
        if evaluation[name] != reference[name]:
            raise ValueError(f"Model regression gate: changed {name}")
    for name in METRIC_KEYS:
        if not math.isclose(evaluation["test_metrics"][name],
                            reference["test_metrics"][name],
                            rel_tol=1e-7, abs_tol=1e-8):
            raise ValueError(f"Model regression gate: changed held-out {name}")
    if evaluation["test_metrics"]["confusion_matrix"] != reference["test_metrics"]["confusion_matrix"]:
        raise ValueError("Model regression gate: changed holdout confusion matrix")
    if decision["methodology"]["holdout_used_for_selection"] is not False:
        raise ValueError("Holdout used in policy selection")
    threshold = float(decision["development_threshold_selection"]["threshold"])
    if not math.isfinite(threshold) or not 0 < threshold <= 1:
        raise ValueError("Invalid development threshold")
    if "model" in evaluation:
        raise ValueError("Unexpected metrics schema")
    return threshold


def verify_model_evidence(model, evaluation, *, source=SOURCE, golden=CHALLENGE):
    """Audit the actual fitted model against a reviewed reference and holdout.

    Only for previously validated, *trusted-local* estimators. Holdout outcomes
    are read to RECHECK a frozen regression contract; neither model selection,
    threshold choice nor campaign policy is changed using these outcomes.
    """
    # Imports here avoid pulling modelling dependencies into hash-only checks.
    from churn_platform.data import load_data
    from churn_platform.evaluation import evaluate_model
    expected = json.loads(Path(golden).read_text())
    if expected.get("version") != 1 or checksum(source) != expected["source_sha256"]:
        raise ValueError("Golden model source digest mismatch")
    indices = expected["row_indices"]
    probabilities = np.asarray(expected["probabilities"], dtype=float)
    if (not isinstance(indices, list) or len(indices) < 5
            or len(set(indices)) != len(indices) or len(indices) != len(probabilities)):
        raise ValueError("Malformed golden model challenge")
    steps = getattr(model, "named_steps", {})
    if not {"features", "preprocessing", "classifier"}.issubset(steps):
        raise ValueError("Release requires the validated modelling pipeline")
    classifier = steps["classifier"]
    if (type(classifier).__name__ != evaluation["selected_model"]
            or classifier.get_params()["C"] != evaluation["selected_parameters"]["classifier__C"]
            or classifier.get_params()["class_weight"] != evaluation["selected_parameters"]["classifier__class_weight"]):
        raise ValueError("Model classifier/hyperparameter mismatch")
    df = load_data(source)
    if min(indices) < 0 or max(indices) >= len(df):
        raise ValueError("Golden challenge row outside source")
    features = df.drop(columns=["Churn", "customerID"])
    actual = np.asarray(model.predict_proba(features.iloc[indices])[:, 1], dtype=float)
    if not np.isfinite(actual).all() or not np.allclose(
        actual, probabilities, rtol=1e-6, atol=1e-7
    ):
        raise ValueError("Model-to-report identity failure: golden probability mismatch")
    _, holdout_X, _, holdout_y = train_test_split(
        features, df["Churn"], stratify=df["Churn"],
        test_size=.2, random_state=42
    )
    measured = evaluate_model(model, holdout_X, holdout_y)
    recorded = evaluation["test_metrics"]
    for name in ("accuracy", "average_precision", "precision", "recall", "pr_auc_trapezoidal"):
        if not math.isclose(measured[name], recorded[name], rel_tol=1e-6, abs_tol=1e-8):
            raise ValueError(f"Model-to-report holdout metric mismatch: {name}")
    if measured["confusion_matrix"] != recorded["confusion_matrix"]:
        raise ValueError("Model-to-report holdout confusion matrix mismatch")
    return float(np.max(np.abs(actual - probabilities)))


def create_manifest(
    *, model_path="best_churn_model.pkl",
    decision_path="decision_results.json",
    evaluation_path="evaluation_results.json",
    output="release_manifest.json",
    reference=BASELINE,
):
    """Issue a manifest only after checking actual model scores and frozen metrics."""
    files = {"model": Path(model_path), "decision": Path(decision_path),
             "evaluation": Path(evaluation_path)}
    evaluation = json.loads(files["evaluation"].read_text())
    decision = json.loads(files["decision"].read_text())
    baseline = json.loads(Path(reference).read_text())
    threshold = _validate_reports(evaluation, decision, baseline)
    # Local models are trusted artifacts. SHA verification alone cannot make
    # untrusted joblib files safe to deserialize.
    observed_error = verify_model_evidence(joblib.load(files["model"]), evaluation)
    hashes = {key: checksum(value) for key, value in files.items()}
    manifest = {
        "version": 2,
        "artifact_sha256": hashes,
        "golden_reference_sha256": checksum(CHALLENGE),
        "source_sha256": checksum(SOURCE),
        "reference_probability_max_absolute_error": observed_error,
        "model_score_verified": True,
        "selected_model": evaluation["selected_model"],
        "threshold": threshold,
        "train_rows": evaluation["train_rows"],
        "holdout_rows": evaluation["test_rows"],
        "holdout_average_precision": evaluation["test_metrics"]["average_precision"],
        "scope": ("Trusted-local estimator fingerprint and holdout parity; "
                  "self-issued hash manifest, not signed authentication, "
                  "a production registry or generalization certification."),
    }
    if output is not None:
        Path(output).write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def verify_release(
    *, model_path="best_churn_model.pkl",
    decision_path="decision_results.json",
    evaluation_path="evaluation_results.json",
    manifest_path="release_manifest.json",
    reference=BASELINE,
):
    """Verify bytes before deserialization; model evidence must then be checked."""
    report = json.loads(Path(manifest_path).read_text())
    files = {"model": Path(model_path), "decision": Path(decision_path),
             "evaluation": Path(evaluation_path)}
    if report.get("version") != 2 or set(report.get("artifact_sha256", {})) != set(files):
        raise ValueError("Invalid release manifest contract")
    if not all(checksum(path) == report["artifact_sha256"][key]
               for key, path in files.items()):
        raise ValueError("Artifact SHA-256 mismatch: scoring refused")
    if (checksum(CHALLENGE) != report.get("golden_reference_sha256")
            or checksum(SOURCE) != report.get("source_sha256")
            or report.get("model_score_verified") is not True):
        raise ValueError("Release reference/source integrity mismatch")
    evaluation = json.loads(files["evaluation"].read_text())
    decision = json.loads(files["decision"].read_text())
    baseline = json.loads(Path(reference).read_text())
    threshold = _validate_reports(evaluation, decision, baseline)
    if not math.isclose(threshold, float(report["threshold"]), rel_tol=0, abs_tol=1e-12):
        raise ValueError("Release manifest threshold mismatch")
    if evaluation["selected_model"] != report["selected_model"]:
        raise ValueError("Release manifest model mismatch")
    if evaluation["train_rows"] != report["train_rows"] or evaluation["test_rows"] != report["holdout_rows"]:
        raise ValueError("Release manifest split size mismatch")
    if not math.isclose(evaluation["test_metrics"]["average_precision"],
                        report["holdout_average_precision"], abs_tol=1e-12):
        raise ValueError("Release manifest metric mismatch")
    return report
