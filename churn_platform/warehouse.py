"""Auditable cross-sectional customer warehouse and SQL intelligence marts.

Local SQLite is deliberately used for repeatable, infrastructure-free runs.
The original dataset is ONE customer snapshot: there are no real transactions,
events, timestamps, interventions or longitudinal churn labels to infer.
"""
import argparse
from contextlib import closing
import hashlib
import json
import os
from importlib import resources
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

SERVICE_COLUMNS = (
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
)
SOURCE_COLUMNS = (
    "customerID", "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    *SERVICE_COLUMNS, "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges", "Churn",
)
WAREHOUSE_VERSION = "4.0"


def read_source(source):
    """Validate input strictly before any database is written."""
    path = Path(source)
    data = pd.read_csv(path, keep_default_na=False)
    if list(data.columns) != list(SOURCE_COLUMNS):
        raise ValueError("Input columns or order differ from the expected Telco schema")
    if data.empty:
        raise ValueError("Source dataset is empty")
    for column in SOURCE_COLUMNS:
        if column == "TotalCharges":
            continue
        if data[column].isna().any() or data[column].astype(str).str.strip().eq("").any():
            raise ValueError(f"Missing or blank required values in {column}")
    if data["customerID"].duplicated().any():
        raise ValueError("Duplicate customerID values")
    for column in ("tenure", "SeniorCitizen", "MonthlyCharges"):
        values = pd.to_numeric(data[column], errors="coerce")
        if values.isna().any() or not np.isfinite(values.to_numpy(dtype=float)).all():
            raise ValueError(f"Invalid numeric values in {column}")
        data[column] = values
    if not (data["tenure"] >= 0).all() or not (data["tenure"] == data["tenure"].astype(int)).all():
        raise ValueError("tenure must be a nonnegative whole number")
    if not data["SeniorCitizen"].isin([0, 1]).all():
        raise ValueError("SeniorCitizen must be 0 or 1")
    if not (data["MonthlyCharges"] >= 0).all():
        raise ValueError("MonthlyCharges must be nonnegative")
    charges_text = data["TotalCharges"].astype(str).str.strip()
    values = pd.to_numeric(charges_text, errors="coerce")
    invalid_charges = charges_text.ne("") & values.isna()
    if invalid_charges.any() or (values.dropna() < 0).any():
        raise ValueError("Invalid TotalCharges values")
    if (values.isna() & data["tenure"].gt(0)).any():
        raise ValueError("Positive-tenure customers cannot have missing TotalCharges")
    data["TotalCharges"] = values
    categorical_domains = {
        "Churn": {"Yes", "No"},
        "PhoneService": {"Yes", "No"},
        "MultipleLines": {"Yes", "No", "No phone service"},
        "InternetService": {"DSL", "Fiber optic", "No"},
        "Contract": {"Month-to-month", "One year", "Two year"},
        "PaperlessBilling": {"Yes", "No"},
        "Partner": {"Yes", "No"},
        "Dependents": {"Yes", "No"},
        "gender": {"Female", "Male"},
    }
    for column in SERVICE_COLUMNS[3:]:
        categorical_domains[column] = {"Yes", "No", "No internet service"}
    for column, allowed in categorical_domains.items():
        if not data[column].isin(allowed).all():
            raise ValueError(f"Unexpected category in {column}")
    if not (data.loc[data["PhoneService"].eq("No"), "MultipleLines"] == "No phone service").all():
        raise ValueError("PhoneService/MultipleLines status mismatch")
    if not (data.loc[data["InternetService"].eq("No"), list(SERVICE_COLUMNS[3:])]
            == "No internet service").all().all():
        raise ValueError("Internet service statuses are inconsistent")
    return data


def _sql(name):
    return resources.files("churn_platform").joinpath("sql", name).read_text(encoding="utf-8")


def _counts(connection):
    names = (
        "dim_customer", "dim_billing_plan", "fact_subscription_snapshot",
        "dim_service", "bridge_customer_service", "fact_churn_label",
    )
    return {table: connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] for table in names}


def _validate_database(connection, count):
    """Fail closed on incomplete or inconsistent relational data."""
    counts = _counts(connection)
    for table in ("dim_customer", "fact_subscription_snapshot", "fact_churn_label"):
        if counts[table] != count:
            raise ValueError(f"{table}: expected {count}, found {counts[table]}")
    if counts["dim_service"] != len(SERVICE_COLUMNS):
        raise ValueError("Incorrect number of service dimensions")
    if counts["bridge_customer_service"] != count * len(SERVICE_COLUMNS):
        raise ValueError("Incomplete customer-to-service bridge")
    for view in ("v_customer_model_input", "v_customer_scoring_input", "v_customer_intelligence"):
        rows = connection.execute(f"SELECT COUNT(*) FROM {view}").fetchone()[0]
        if rows != count:
            raise ValueError(f"{view}: expected {count}, found {rows}")
    if connection.execute("PRAGMA foreign_key_check").fetchall():
        raise ValueError("Broken foreign key relationships")
    if connection.execute(
        "SELECT COUNT(*) FROM v_customer_model_input WHERE Churn NOT IN ('Yes','No')"
    ).fetchone()[0]:
        raise ValueError("Invalid churn labels in model view")
    return counts


def _load_database(connection, data, source_path, sha):
    """Insert normalized tables in a single transaction."""
    connection.executescript(_sql("warehouse_schema.sql"))
    connection.executescript(_sql("customer_marts.sql"))
    with connection:
        connection.execute(
            """INSERT INTO source_manifest
               (source_sha256, source_filename, source_record_count, schema_version,
                source_snapshot_date, dataset_kind)
               VALUES (?, ?, ?, ?, NULL, 'cross_sectional_snapshot')""",
            (sha, Path(source_path).name, len(data), WAREHOUSE_VERSION),
        )
        plans = sorted({
            (row.Contract, row.PaperlessBilling, row.PaymentMethod)
            for row in data.itertuples(index=False)
        })
        connection.executemany(
            "INSERT INTO dim_billing_plan(plan_id,contract,paperless_billing,payment_method) VALUES (?,?,?,?)",
            [(i, *plan) for i, plan in enumerate(plans, start=1)],
        )
        plan_map = {plan: i for i, plan in enumerate(plans, start=1)}
        connection.executemany(
            "INSERT INTO dim_service(service_code) VALUES (?)",
            [(name,) for name in SERVICE_COLUMNS],
        )
        customers, subscriptions, services, labels = [], [], [], []
        for row_num, row in enumerate(data.itertuples(index=False), 1):
            customer_id = row.customerID
            customers.append((customer_id, row_num, row.gender, int(row.SeniorCitizen),
                              row.Partner, row.Dependents))
            plan_id = plan_map[(row.Contract, row.PaperlessBilling, row.PaymentMethod)]
            total = None if pd.isna(row.TotalCharges) else float(row.TotalCharges)
            subscriptions.append((customer_id, plan_id, int(row.tenure),
                                  float(row.MonthlyCharges), total, sha))
            services.extend((customer_id, code, getattr(row, code)) for code in SERVICE_COLUMNS)
            labels.append((customer_id, int(row.Churn == "Yes")))
        connection.executemany(
            """INSERT INTO dim_customer
               (customer_id,source_row,gender,senior_citizen,partner,dependents)
               VALUES (?,?,?,?,?,?)""", customers,
        )
        connection.executemany(
            """INSERT INTO fact_subscription_snapshot
               (customer_id,plan_id,tenure_months,monthly_charges,total_charges,source_sha256)
               VALUES (?,?,?,?,?,?)""", subscriptions,
        )
        connection.executemany(
            """INSERT INTO bridge_customer_service
               (customer_id,service_code,service_status) VALUES (?,?,?)""", services,
        )
        connection.executemany(
            "INSERT INTO fact_churn_label(customer_id,churned) VALUES (?,?)", labels,
        )


def export_views(connection, output_dir):
    """Export stable source-order training records and label-free scoring rows."""
    output_dir = Path(output_dir)
    query_order = " JOIN dim_customer c ON c.customer_id = v.customerID ORDER BY c.source_row"
    definitions = {
        "customer_model_input.csv": "SELECT v.* FROM v_customer_model_input v" + query_order,
        "customer_scoring_input.csv": "SELECT v.* FROM v_customer_scoring_input v" + query_order,
        "customer_intelligence_mart.csv": "SELECT v.* FROM v_customer_intelligence v" + query_order,
        "observed_churn_cohorts.csv": (
            "SELECT * FROM v_observed_churn_cohorts ORDER BY retention_cohort"
        ),
    }
    for filename, sql in definitions.items():
        pd.read_sql_query(sql, connection).to_csv(output_dir / filename, index=False)
    return {filename: int(len(pd.read_csv(output_dir / filename))) for filename in definitions}


def build_warehouse(source, output_dir="warehouse_outputs", replace=False):
    """Atomic first build; reruns with identical content are idempotent.

    A different source requires explicit --replace. If loading fails, the
    existing database remains intact.
    """
    source = Path(source)
    validated = read_source(source)
    sha = hashlib.sha256(source.read_bytes()).hexdigest()
    output_dir = Path(output_dir)
    db_path = output_dir / "customer_warehouse.sqlite"
    output_dir.mkdir(parents=True, exist_ok=True)
    mode = "built"
    existing = db_path.exists()
    if existing and not replace:
        with closing(sqlite3.connect(db_path)) as connection:
            connection.execute("PRAGMA foreign_keys=ON")
            manifest = connection.execute(
                "SELECT source_sha256, schema_version, source_record_count FROM source_manifest"
            ).fetchall()
            if manifest != [(sha, WAREHOUSE_VERSION, len(validated))]:
                raise ValueError("Warehouse source/version differs; use --replace to rebuild")
            _validate_database(connection, len(validated))
        mode = "reused"
    else:
        temporary = output_dir / "customer_warehouse.building.sqlite"
        if temporary.exists():
            temporary.unlink()
        try:
            with closing(sqlite3.connect(temporary)) as connection:
                connection.execute("PRAGMA foreign_keys=ON")
                _load_database(connection, validated, source, sha)
                _validate_database(connection, len(validated))
            os.replace(temporary, db_path)
        finally:
            if temporary.exists():
                temporary.unlink()

    with closing(sqlite3.connect(db_path)) as connection:
        connection.execute("PRAGMA foreign_keys=ON")
        counts = _validate_database(connection, len(validated))
        exports = export_views(connection, output_dir)
        customers = int(counts["dim_customer"])
        observed_churners = connection.execute(
            "SELECT SUM(churned) FROM fact_churn_label"
        ).fetchone()[0]
        cohorts = pd.read_sql_query(
            "SELECT * FROM v_observed_churn_cohorts ORDER BY retention_cohort", connection
        )
        metrics = {
            "mode": mode,
            "dataset_kind": "cross_sectional_snapshot",
            "source_snapshot_date": None,
            "source_sha256": sha,
            "schema_version": WAREHOUSE_VERSION,
            "source_rows": len(validated),
            "observed_churners": int(observed_churners),
            "observed_churn_rate": float(observed_churners / customers),
            "missing_source_total_charges": int(validated["TotalCharges"].isna().sum()),
            "table_row_counts": counts,
            "exports_row_counts": exports,
            "number_of_observed_cohorts": int(len(cohorts)),
            "explicit_limitations": (
                "Single unlabeled-in-time cross-sectional customer snapshot. "
                "No real transactions, longitudinal events, source snapshot date, "
                "or intervention effect data."
            ),
        }
    (output_dir / "warehouse_validation.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="WA_Fn-UseC_-Telco-Customer-Churn.csv")
    parser.add_argument("--output-dir", default="warehouse_outputs")
    parser.add_argument("--replace", action="store_true")
    arguments = parser.parse_args()
    print(json.dumps(build_warehouse(arguments.source, arguments.output_dir,
                                     replace=arguments.replace), indent=2))


if __name__ == "__main__":
    main()
