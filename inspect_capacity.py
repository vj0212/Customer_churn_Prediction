"""Reconstruct cumulative and incremental list quality from saved aggregate counts."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def table():
    ranking = json.loads((ROOT / "docs/figures/metrics.json").read_text())
    fixture = json.loads((ROOT / "tests/fixtures/batch01_reference.json").read_text())
    positives = sum(fixture["test_metrics"]["confusion_matrix"][1])
    prev_size = prev_hits = 0
    for pct, v in sorted(ranking["retention"]["top_k"].items(), key=lambda x: int(x[0])):
        size, hits = v["targeted_customers"], v["observed_churners"]
        extra, found = size - prev_size, hits - prev_hits
        if not (0 <= found <= extra and extra > 0 and hits <= positives and size <= fixture["test_rows"]):
            raise ValueError("Inconsistent nested contact lists")
        row = f"| {pct}% | {size} | {hits} | {hits/size:.2%} | {hits/positives:.2%} |"
        yield row, extra, found
        prev_size, prev_hits = size, hits


if __name__ == "__main__":
    print(" List   Size   Churners   Precision   Recall       Additional reviews")
    for row, extra, found in table():
        print(f"{row}  +{found} historical churners in {extra} reviews ({found/extra:.2%})")
