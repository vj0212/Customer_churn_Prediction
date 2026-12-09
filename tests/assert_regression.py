"""Compare end-to-end Batch 2 results to independently verified Batch 1 results."""
import json
import math
from pathlib import Path

root = Path(__file__).resolve().parents[1]
reference = json.loads((root / "tests/fixtures/batch01_reference.json").read_text())
actual = json.loads((root / "evaluation_results.json").read_text())

def compare(expected, received, key="root"):
    if isinstance(expected, dict):
        assert isinstance(received, dict) and expected.keys() == received.keys(), f"{key}: object keys differ"
        for child, value in expected.items():
            compare(value, received[child], f"{key}.{child}")
    elif isinstance(expected, list):
        assert isinstance(received, list) and len(expected) == len(received), f"{key}: list length differs"
        for i, (a, b) in enumerate(zip(expected, received)):
            compare(a, b, f"{key}[{i}]")
    elif isinstance(expected, float):
        assert math.isclose(expected, received, rel_tol=1e-6, abs_tol=1e-8), f"{key}: expected {expected}, received {received}"
    else:
        assert expected == received, f"{key}: expected {expected}, received {received}"

compare(reference, actual)
print("Batch 1 numerical regression passed: model, hyperparameters, all CV scores and holdout metrics.")
