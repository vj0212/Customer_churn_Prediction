"""End-to-end mart QA after CLI execution."""
import json
from pathlib import Path
import pandas as pd
import numpy as np
from churn_platform.mart import build_mart
from churn_platform.data import load_data

metrics = json.loads(Path("mart_quality_report.json").read_text())
csv = pd.read_csv("customer_feature_mart.csv")
raw = load_data("WA_Fn-UseC_-Telco-Customer-Churn.csv")
assert len(csv) == metrics["mart_rows"] == len(raw) == 7043
assert csv["customer_id"].is_unique
assert (csv["churn"].value_counts().sort_index().to_dict()
        == raw["Churn"].value_counts().sort_index().to_dict())
assert csv["service_count"].between(0, 9).all()
assert csv["historical_revenue_proxy"].ge(0).all()
assert metrics["source_type"] == "single static customer snapshot, no historical event stream"
fresh, report = build_mart()
pd.testing.assert_frame_equal(csv, fresh, check_dtype=False, rtol=1e-10, atol=1e-10)
assert report == metrics
print("Static snapshot mart, grain, data quality and rebuild validation passed.")
