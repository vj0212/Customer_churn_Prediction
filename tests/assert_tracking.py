"""Read back a real local MLflow run and verify its artifacts and metrics."""
import hashlib
import json
import sqlite3
from pathlib import Path
from urllib.parse import urlparse, unquote

import mlflow
from mlflow.tracking import MlflowClient

summary = json.loads(Path("tracking_summary.json").read_text())
evaluation = json.loads(Path("evaluation_results.json").read_text())
decision = json.loads(Path("decision_results.json").read_text())
data_sha = hashlib.sha256(Path("WA_Fn-UseC_-Telco-Customer-Churn.csv").read_bytes()).hexdigest()
model_sha = hashlib.sha256(Path("best_churn_model.pkl").read_bytes()).hexdigest()
assert summary["source_sha256"] == data_sha
assert summary["model_sha256"] == model_sha
assert summary["selected_model"] == evaluation["selected_model"]
assert abs(summary["holdout_average_precision"] - evaluation["test_metrics"]["average_precision"]) < 1e-12
assert abs(summary["threshold"] - decision["development_threshold_selection"]["threshold"]) < 1e-12

backend = Path("mlruns_local/tracking.db").resolve()
assert backend.is_file()
mlflow.set_tracking_uri("sqlite:///" + backend.as_posix())
client = MlflowClient()
run = client.get_run(summary["run_id"])
assert run.info.status == "FINISHED"
assert run.data.tags["dataset_sha256"] == data_sha
assert run.data.tags["model_sha256"] == model_sha
assert run.data.params["selected_model"] == evaluation["selected_model"]
assert abs(run.data.metrics["holdout_average_precision"] -
           evaluation["test_metrics"]["average_precision"]) < 1e-12
assert abs(run.data.metrics["holdout_targeted_recall"] -
           decision["holdout_development_selected_decision"]["recall"]) < 1e-12
artifact_uri = urlparse(run.info.artifact_uri)
assert artifact_uri.scheme == "file", run.info.artifact_uri
artifact_root = Path(unquote(artifact_uri.path)).resolve()
assert artifact_root.is_relative_to(Path("mlruns_local").resolve())
for rel in summary["artifact_paths"]:
    assert (artifact_root / rel).is_file(), rel
assert hashlib.sha256((artifact_root / "model/best_churn_model.pkl").read_bytes()).hexdigest() == model_sha
for report_name in ("evaluation_results.json", "decision_results.json"):
    assert (artifact_root / "reports" / report_name).read_bytes() == Path(report_name).read_bytes()
assert (artifact_root / "environment/pyproject.toml").read_bytes() == Path("pyproject.toml").read_bytes()

# Independently verify the tracking store recorded exactly one run.
with sqlite3.connect(backend) as conn:
    assert conn.execute("SELECT count(*) FROM runs").fetchone()[0] == 1
print("MLflow run, dataset lineage, logged metrics and model artifacts verified.")
