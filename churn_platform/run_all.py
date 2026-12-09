"""One-command local run of the complete offline portfolio pipeline.

Runs from the repository root even when launched from another working dir.
MLflow is optional because it requires the separately isolated tracking venv.
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULES = (
    "churn_platform.mart",
    "churn_platform.training",
    "churn_platform.value",
    "churn_platform.reporting",
    "churn_platform.explanations",
    "churn_platform.monitoring",
    "churn_platform.monitoring:release",
    "churn_platform.economics",
    "churn_platform.uplift",
)


def commands(skip_training=False):
    result = []
    for module in MODULES:
        if module == "churn_platform.training" and skip_training:
            continue
        if module.endswith(":release"):
            result.append([sys.executable, "-c",
                "from churn_platform.monitoring import release_main; release_main()"])
        else:
            result.append([sys.executable, "-m", module])
    return result


def main():
    p = argparse.ArgumentParser(description="Rebuild the coherent local churn-intelligence project")
    p.add_argument("--dry-run", action="store_true",
                   help="Print commands without executing (no model files required)")
    p.add_argument("--skip-training", action="store_true",
                   help="Use already generated trusted model artifacts")
    args = p.parse_args()
    for command in commands(args.skip_training):
        print("Executing:", " ".join(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, check=True, cwd=ROOT)
    if not args.dry_run:
        print("Completed data, model, integrity, explanations, financial scenarios and synthetic trial.")


if __name__ == "__main__":
    main()
