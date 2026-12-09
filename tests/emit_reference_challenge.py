"""CI-only: emit fixed model fingerprint candidates from actual trained model.

Review output before committing as independent frozen release challenge.
No labels, personal details or customer identifiers are printed.
"""
import hashlib
import json
import joblib
from churn_platform.data import load_data
from churn_platform.mart import SOURCE

indices = (0, 5, 41, 125, 404, 1031, 2530, 4000, 7035)
raw = load_data(SOURCE)
frame = raw.drop(columns=["Churn", "customerID"]).iloc[list(indices)]
model = joblib.load("best_churn_model.pkl")
probabilities = model.predict_proba(frame)[:, 1]
print("RELEASE_CHALLENGE_JSON:" + json.dumps({
    "version": 1, "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
    "row_indices": indices, "probabilities": [float(p) for p in probabilities],
}, sort_keys=True), flush=True)
