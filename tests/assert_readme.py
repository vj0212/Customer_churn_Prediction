"""Documentation evidence integrity for the public GitHub project page."""
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))
from inspect_capacity import table

# Preserve all existing guide, figure and metric checks below.
readme = (ROOT / "TECHNICAL_GUIDE.md").read_text(encoding="utf-8")
overview = (ROOT / "README.md").read_text(encoding="utf-8")
assert overview.startswith("# Customer Churn Intelligence |")
assert "TECHNICAL_GUIDE.md" in overview and "inspect_capacity.py" in overview
assert overview.count(chr(96) * 3) % 2 == 0
for entry, _, _ in table():
    assert entry in overview, entry
for target in re.findall(r"\]\(([^)]+)\)", overview):
    if not target.startswith(("https://", "http://", "#")):
        assert (ROOT / target.split("#", 1)[0]).is_file(), target


assert readme.startswith("# Customer Churn Intelligence |")
assert readme.count(chr(96) * 3) % 2 == 0, "Unmatched Markdown code fences"
assert readme.count(chr(96) * 3 + "mermaid") == 2
assert "churn-project" in readme and "churn-project --skip-training" in readme
assert "python -m pip install -r requirements.txt" in readme
assert "requirements-tracking.txt" in readme
assert "POST /retention/plan" in readme
assert "no-contact" in readme.lower()
assert "synthetic" in readme.lower()

headings = list(re.finditer(r"^(#{2,3}) +([^\n]+)$", readme, re.M))
leaf_count = 0
for idx, heading in enumerate(headings):
    level = len(heading.group(1))
    following = headings[idx + 1] if idx + 1 < len(headings) else None
    if following and len(following.group(1)) > level:
        continue
    leaf_count += 1
    end = following.start() if following else len(readme)
    content = readme[heading.start():end]
    assert "> **Before vs Now:**" in content, f"Missing transition note after {heading.group(2)}"
assert leaf_count >= 25

links = re.findall(r"\]\(([^)]+)\)", readme)
for link in links:
    if link.startswith(("https://", "http://", "#", "mailto:")):
        continue
    file = link.split("#", 1)[0]
    assert (ROOT / file).is_file(), f"README local path missing: {file}"

svg_files = sorted((ROOT / "docs").glob("*/*.svg"))
assert len(svg_files) == 19, f"Expected 19 versioned SVG figures, found {len(svg_files)}"
images = re.findall(r"^!\[[^\]]*\]\(([^)]+)\)$", readme, re.M)
assert len(images) >= 17
assert all((ROOT / path).is_file() for path in images)

fixture = json.loads((ROOT / "tests/fixtures/batch01_reference.json").read_text())
ranking = json.loads((ROOT / "docs/figures/metrics.json").read_text())
economics = json.loads((ROOT / "docs/economics/summary.json").read_text())
uplift = json.loads((ROOT / "docs/uplift/summary.json").read_text())
explanation = json.loads((ROOT / "docs/explanations/summary.json").read_text())
monitoring = json.loads((ROOT / "docs/monitoring/summary.json").read_text())

assert fixture["train_rows"] == 5634 and fixture["test_rows"] == 1409
assert ranking["value"]["source_customers"] == 7043
assert ranking["retention"]["top_k"]["10"]["targeted_customers"] == 141
assert ranking["retention"]["top_k"]["10"]["observed_churners"] == 110
assert math.isclose(fixture["test_metrics"]["average_precision"],
                    ranking["model"]["holdout_average_precision"], abs_tol=1e-12)
assert f'{fixture["test_metrics"]["average_precision"]:.4f}' in readme
assert f'{ranking["retention"]["top_k"]["10"]["lift_at_k"]:.2f}×' in readme
assert f'{ranking["retention"]["development_selected"]["threshold"]:.5f}' in readme
assert explanation["holdout_rows_explained"] == 1409
assert explanation["maximum_saved_score_discrepancy"] == 0

assert economics["population"] == 1409
assert sum(economics["action_counts"].values()) == 1409
assert economics["action_counts"]["no_contact"] == 976
net = economics["top_10_percent"]
assert net["contacts"] == 141 and net["capacity"] == 141
assert math.isclose(net["modeled_gross"] - net["modeled_cost"],
                    net["modeled_net"], abs_tol=1e-8)
assert "$" + f'{net["modeled_net"]:,.2f}' in readme
assert "$" + f'{net["modeled_gross"]:,.2f}' in readme
assert "$" + f'{net["modeled_cost"]:,.2f}' in readme
assert f'{100 * net["common_effect_break_even"]:.2f}%' in readme

assert uplift["total_synthetic_customers"] == 6500
assert uplift["train_n"] == 4550 and uplift["heldout_n"] == 1950
assert f'{uplift["heldout_cate_rmse_against_known_simulator_truth"]:.4f}' in readme
assert f'{uplift["heldout_cate_correlation_against_known_simulator_truth"]:.3f}' in readme
assert "SAME dataset" in monitoring["scope"]
assert f'{monitoring["input_distribution_checks"]["tenure"]["value"]:.4f}' in readme

assert f'{fixture["test_metrics"]["average_precision"]:.4f}' in overview
assert f'{ranking["retention"]["top_k"]["10"]["lift_at_k"]:.2f}×' in overview
print(json.dumps({
    "overview_characters": len(overview), "guide_characters": len(readme),
    "headings": len(headings),
    "leaf_sections_with_before_vs_now": leaf_count,
    "embedded_images": len(images),
    "checked_in_svg_figures": len(svg_files),
    "mermaid_diagrams": 2,
    "numerical_provenance": "verified",
    "relative_links": "verified",
}, indent=2))
