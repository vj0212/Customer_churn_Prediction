"""Fail-closed, locally attested scoring artifacts; NOT a remote model registry.

Only create manifests from the audited local pipeline outputs. At API startup,
verify the exact model, model evaluation and decision-policy bytes. File hashes
are integrity checks, NOT signatures or evidence of trusted provenance.
"""
import hashlib
import json
import math
from pathlib import Path

BASELINE = Path(__file__).resolve().parents[1] / "tests/fixtures/batch01_reference.json"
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


def create_manifest(
    *, model_path="best_churn_model.pkl",
    decision_path="decision_results.json",
    evaluation_path="evaluation_results.json",
    output="release_manifest.json",
    reference=BASELINE,
):
    """Issue a hash-bound release manifest only after model regression checks."""
    files = {"model": Path(model_path), "decision": Path(decision_path),
             "evaluation": Path(evaluation_path)}
    evaluation = json.loads(files["evaluation"].read_text())
    decision = json.loads(files["decision"].read_text())
    baseline = json.loads(Path(reference).read_text())
    threshold = _validate_reports(evaluation, decision, baseline)
    hashes = {key: checksum(value) for key, value in files.items()}
    model = {
        "version": 1,
        "artifact_sha256": hashes,
        "selected_model": evaluation["selected_model"],
        "threshold": threshold,
        "train_rows": evaluation["train_rows"],
        "holdout_rows": evaluation["test_rows"],
        "holdout_average_precision": evaluation["test_metrics"]["average_precision"],
        "scope": ("Local integrity and regression gate for the static snapshot "
                  "pipeline, NOT model registry, production approval or "
                  "independent generalization certification."),
    }
    if output is not None:
        Path(output).write_text(json.dumps(model, indent=2) + "\n")
    return model


def verify_release(
    *, model_path="best_churn_model.pkl",
    decision_path="decision_results.json",
    evaluation_path="evaluation_results.json",
    manifest_path="release_manifest.json",
    reference=BASELINE,
):
    """Reject missing, swapped or tampered scoring artifacts before loading joblib."""
    report = json.loads(Path(manifest_path).read_text())
    files = {"model": Path(model_path), "decision": Path(decision_path),
             "evaluation": Path(evaluation_path)}
    if report.get("version") != 1 or set(report.get("artifact_sha256", {})) != set(files):
        raise ValueError("Invalid release manifest contract")
    if not all(checksum(path) == report["artifact_sha256"][key]
               for key, path in files.items()):
        raise ValueError("Artifact SHA-256 mismatch: scoring refused")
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
