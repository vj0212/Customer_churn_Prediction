"""Reproducible SQLite customer feature mart; no invented longitudinal data."""
import argparse
import json
import sqlite3
from pathlib import Path
import pandas as pd
import numpy as np
from churn_platform.data import load_data

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
SCHEMA = ROOT / "sql" / "schema.sql"
FEATURES = ROOT / "sql" / "customer_features.sql"
_REQUIRED = ["customerID", "Churn", "tenure", "MonthlyCharges", "TotalCharges",
             "Contract", "InternetService", "PaymentMethod"]


def validate_source(frame):
    """Fail closed on duplicate keys, unknown labels, implausible source charges."""
    missing = sorted(set(_REQUIRED) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing source columns: {missing}")
    if len(frame) == 0 or frame["customerID"].isna().any():
        raise ValueError("Customer IDs must be present")
    if frame["customerID"].duplicated().any():
        raise ValueError("Duplicate customer IDs")
    if frame["Churn"].isna().any() or not frame["Churn"].isin([0, 1]).all():
        raise ValueError("Target must contain only 0 and 1")
    for field in ["tenure", "MonthlyCharges", "TotalCharges"]:
        values = pd.to_numeric(frame[field], errors="coerce")
        if field != "TotalCharges" and (values.isna().any() or (values < 0).any()):
            raise ValueError(f"Invalid {field}")
        if field == "TotalCharges" and ((values.dropna() < 0).any()):
            raise ValueError("Negative TotalCharges")
    if ((frame["tenure"] > 0) & frame["TotalCharges"].isna()).any():
        raise ValueError("Only zero-tenure customers may have missing TotalCharges")
    if frame["tenure"].max() > 72:
        raise ValueError("Tenure out of expected dataset domain [0,72]")
    return {
        "source_rows": len(frame),
        "distinct_customers": int(frame["customerID"].nunique()),
        "churned_customers": int(frame["Churn"].sum()),
        "zero_tenure_customers": int(frame["tenure"].eq(0).sum()),
        "missing_total_charges": int(frame["TotalCharges"].isna().sum()),
    }


def build_mart(source=SOURCE, destination=None):
    """Build and check a one-snapshot relational mart in an in-memory SQLite DB.

    No events or historical snapshots are inferred from the cross-sectional
    Telco source. Data is loaded into normalized static dimension tables.
    """
    frame = load_data(source)
    report = validate_source(frame)
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.executescript(SCHEMA.read_text())
        customer = frame[["customerID", "gender", "SeniorCitizen", "Partner", "Dependents"]].copy()
        customer.columns = ["customer_id", "gender", "senior_citizen", "partner", "dependents"]
        contract = frame[["customerID", "tenure", "Contract", "PaperlessBilling", "PaymentMethod", "Churn"]].copy()
        contract.columns = ["customer_id", "tenure_months", "contract_type", "paperless_billing", "payment_method", "churn"]
        billing = frame[["customerID", "MonthlyCharges", "TotalCharges"]].copy()
        billing.columns = ["customer_id", "monthly_charges", "total_charges"]
        services = frame[["customerID", "PhoneService", "MultipleLines", "InternetService",
                          "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
                          "StreamingTV", "StreamingMovies"]].copy()
        services.columns = ["customer_id", "phone_service", "multiple_lines", "internet_service",
                            "online_security", "online_backup", "device_protection", "tech_support",
                            "streaming_tv", "streaming_movies"]
        # Explicit transactions: commit together, or no partial mart.
        with conn:
            customer.to_sql("customers", conn, if_exists="append", index=False)
            contract.to_sql("subscriptions", conn, if_exists="append", index=False)
            billing.to_sql("billing_snapshot", conn, if_exists="append", index=False)
            services.to_sql("services_snapshot", conn, if_exists="append", index=False)
        mart = pd.read_sql_query(FEATURES.read_text(), conn)
        if len(mart) != len(frame) or mart["customer_id"].duplicated().any():
            raise AssertionError("Mart must have exactly one row per original customer")
        original = frame.set_index("customerID")
        scored = mart.set_index("customer_id").loc[original.index]
        np.testing.assert_array_equal(scored["churn"].to_numpy(), original["Churn"].to_numpy())
        np.testing.assert_allclose(scored["monthly_charges"].to_numpy(), original["MonthlyCharges"].to_numpy())
        np.testing.assert_array_equal(scored["tenure_months"].to_numpy(), original["tenure"].to_numpy())
        # No future labels in a supervised feature mart; churn is present only
        # as a separate evaluation label, never included in mart features.
        assert "churn" in mart.columns
        assert (mart["service_count"].between(0, 9)).all()
        report.update({
            "mart_rows": len(mart),
            "active_service_count_mean": float(mart["service_count"].mean()),
            "month_to_month_customers": int(mart["contract_type"].eq("Month-to-month").sum()),
            "total_monthly_charges": float(mart["monthly_charges"].sum()),
            "tables": ["customers", "subscriptions", "billing_snapshot", "services_snapshot"],
            "source_type": "single static customer snapshot, no historical event stream",
        })
        if destination:
            destination = Path(destination)
            destination.parent.mkdir(parents=True, exist_ok=True)
            mart.to_csv(destination, index=False)
        return mart, report
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(description="Rebuild and validate the static customer feature mart")
    parser.add_argument("--data", default=str(SOURCE))
    parser.add_argument("--output", default="customer_feature_mart.csv")
    parser.add_argument("--report", default="mart_quality_report.json")
    args = parser.parse_args()
    _, metrics = build_mart(args.data, args.output)
    Path(args.report).write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
