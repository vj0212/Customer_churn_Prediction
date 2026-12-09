"""Opt-in local MLflow tracking with auditable model and dataset lineage.

Tracking writes to a local SQLite backend and local artifact store. No
third-party tracking server, remote model registry, or CI secret is required.
"""
import argparse
import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path

import joblib
import mlflow
import pandas as pd
import sklearn
import xgboost

from churn_platform.mart import ROOT, SOURCE


def sha256_file(path):
    """Content-address an input or output. Never silently hash a missing file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def repository_commit():
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, capture_output=True,
            text=True, timeout=5,
        )
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return "unavailable"


def _as_params(mapping, prefix):
    return {f"{prefix}.{key}": str(value) for key, value in mapping.items()}


def track_completed_run(
    *,
    evaluation_path="evaluation_results.json",
    decision_path="decision_results.json",
    model_path="best_churn_model.pkl",
    data_path=SOURCE,
    tracking_dir="mlruns_local",
    experiment="telco-churn",
):
    """Log a COMPLETED and validated run; no retraining or new model selection.

    The training script creates outputs first. This function checks those
    outputs and logs the actual evaluated pipeline to an isolated MLflow
    SQLite backend. The original outputs and numerical metrics are unchanged.
    """
    eval_path = Path(evaluation_path).resolve()
    dec_path = Path(decision_path).resolve()
    model_file = Path(model_path).resolve()
    source_file = Path(data_path).resolve()
    required = [eval_path, dec_path, model_file, source_file]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"Missing tracking input: {path}")
    evaluation = json.loads(eval_path.read_text())
    decision = json.loads(dec_path.read_text())
    assert evaluation["train_rows"] + evaluation["test_rows"] == 7043
    assert decision["methodology"]["holdout_used_for_selection"] is False
    selected = evaluation["selected_model"]
    if selected not in evaluation["development_cv_average_precision"]:
        raise ValueError("Selected model not present in CV scores")

    model = joblib.load(model_file)
    # Check logged estimator identity, not merely a filename.
    classifier_name = type(model.named_steps["classifier"]).__name__
    known = {"LogisticRegression": "LogisticRegression",
             "RandomForest": "RandomForestClassifier", "XGBoost": "XGBClassifier"}
    if classifier_name != known[selected]:
        raise ValueError("Persisted classifier does not match evaluation report")

    tracking_root = Path(tracking_dir).resolve()
    tracking_root.mkdir(parents=True, exist_ok=True)
    database = tracking_root / "tracking.db"
    artifact_dir = tracking_root / "artifacts"
    artifact_dir.mkdir(exist_ok=True)
    # URI is local to this execution. GitHub Actions uploads the SQLite DB and
    # artifacts for offline inspection; it is not a hosted tracking service.
    mlflow.set_tracking_uri("sqlite:///" + database.as_posix())
    experiment_obj = mlflow.get_experiment_by_name(experiment)
    if experiment_obj is None:
        mlflow.create_experiment(experiment, artifact_location=artifact_dir.as_uri())
    mlflow.set_experiment(experiment)

    run_tag = {
        "git_commit": repository_commit(),
        "dataset_sha256": sha256_file(source_file),
        "model_sha256": sha256_file(model_file),
        "experiment_purpose": "retention_churn_classification",
        "evaluation_policy": "CV model selection; untouched holdout once",
        "holdout_used_for_threshold_selection": "false",
        "python_version": platform.python_version(),
        "sklearn_version": sklearn.__version__,
        "xgboost_version": xgboost.__version__,
        "pandas_version": pd.__version__,
    }

    with mlflow.start_run(run_name=f"{selected}-validated") as run:
        mlflow.set_tags(run_tag)
        mlflow.log_params({
            "selected_model": selected,
            "train_rows": int(evaluation["train_rows"]),
            "test_rows": int(evaluation["test_rows"]),
            "threshold_objective": "development_oof_f2",
            "threshold": str(decision["development_threshold_selection"]["threshold"]),
            **_as_params(evaluation["selected_parameters"], "best"),
        })
        mlflow.log_metrics({
            **{f"cv_average_precision_{name}": float(value)
               for name, value in evaluation["development_cv_average_precision"].items()},
            **{f"holdout_{name}": float(value)
               for name, value in evaluation["test_metrics"].items()
               if isinstance(value, (float, int))},
            "holdout_default_recall": float(decision["holdout_default_decision"]["recall"]),
            "holdout_targeted_recall": float(
                decision["holdout_development_selected_decision"]["recall"]
            ),
            "holdout_targeted_precision": float(
                decision["holdout_development_selected_decision"]["precision"]
            ),
            "holdout_brier": float(
                decision["holdout_probability_diagnostics"]["brier_score"]
            ),
        })
        mlflow.log_artifact(str(eval_path), artifact_path="reports")
        mlflow.log_artifact(str(dec_path), artifact_path="reports")
        mlflow.log_artifact(str(model_file), artifact_path="model")
        mlflow.log_artifact(str(source_file.parent / "pyproject.toml"),
                            artifact_path="environment")
        run_id = run.info.run_id

    return {
        "run_id": run_id,
        "experiment": experiment,
        "experiment_id": mlflow.get_experiment_by_name(experiment).experiment_id,
        "tracking_backend": "local_sqlite",
        "selected_model": selected,
        "source_sha256": run_tag["dataset_sha256"],
        "model_sha256": run_tag["model_sha256"],
        "holdout_average_precision": evaluation["test_metrics"]["average_precision"],
        "threshold": decision["development_threshold_selection"]["threshold"],
        "git_commit": run_tag["git_commit"],
        "artifact_paths": ["reports/evaluation_results.json",
                           "reports/decision_results.json",
                           "model/best_churn_model.pkl",
                           "environment/pyproject.toml"],
        "limitations": "No remote registry, promotion gate, or distributed tracking.",
    }


def main():
    parser = argparse.ArgumentParser(description="Log completed churn run to local MLflow")
    parser.add_argument("--tracking-dir", default="mlruns_local")
    parser.add_argument("--experiment", default="telco-churn")
    parser.add_argument("--data", default=str(SOURCE))
    args = parser.parse_args()
    summary = track_completed_run(tracking_dir=args.tracking_dir,
                                  experiment=args.experiment, data_path=args.data)
    Path("tracking_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
