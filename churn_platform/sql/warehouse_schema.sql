-- Batch 4: one reproducible cross-sectional source snapshot.
-- No transaction/event timeline exists in the public Telco file. Do not
-- reinterpret tenure or TotalCharges as individual billing transactions.
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS source_manifest (
    source_sha256 TEXT PRIMARY KEY,
    source_filename TEXT NOT NULL,
    source_record_count INTEGER NOT NULL CHECK(source_record_count > 0),
    schema_version TEXT NOT NULL,
    source_snapshot_date TEXT,  -- intentionally NULL: source does not provide it
    dataset_kind TEXT NOT NULL CHECK(dataset_kind='cross_sectional_snapshot')
);

CREATE TABLE IF NOT EXISTS dim_customer (
    customer_id TEXT PRIMARY KEY,
    source_row INTEGER NOT NULL UNIQUE CHECK(source_row > 0),
    gender TEXT NOT NULL,
    senior_citizen INTEGER NOT NULL CHECK(senior_citizen IN (0,1)),
    partner TEXT NOT NULL,
    dependents TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS dim_billing_plan (
    plan_id INTEGER PRIMARY KEY,
    contract TEXT NOT NULL,
    paperless_billing TEXT NOT NULL,
    payment_method TEXT NOT NULL,
    UNIQUE(contract, paperless_billing, payment_method)
);

CREATE TABLE IF NOT EXISTS fact_subscription_snapshot (
    customer_id TEXT PRIMARY KEY REFERENCES dim_customer(customer_id),
    plan_id INTEGER NOT NULL REFERENCES dim_billing_plan(plan_id),
    tenure_months INTEGER NOT NULL CHECK(tenure_months >= 0),
    monthly_charges REAL NOT NULL CHECK(monthly_charges >= 0),
    total_charges REAL CHECK(total_charges IS NULL OR total_charges >= 0),
    source_sha256 TEXT NOT NULL REFERENCES source_manifest(source_sha256)
);

CREATE TABLE IF NOT EXISTS dim_service (
    service_code TEXT PRIMARY KEY
);

CREATE TABLE IF NOT EXISTS bridge_customer_service (
    customer_id TEXT NOT NULL REFERENCES dim_customer(customer_id),
    service_code TEXT NOT NULL REFERENCES dim_service(service_code),
    service_status TEXT NOT NULL,
    PRIMARY KEY(customer_id, service_code)
);

-- Labels are physically separate: predictive SQL marts must not include them.
CREATE TABLE IF NOT EXISTS fact_churn_label (
    customer_id TEXT PRIMARY KEY REFERENCES dim_customer(customer_id),
    churned INTEGER NOT NULL CHECK(churned IN (0,1))
);
CREATE INDEX IF NOT EXISTS ix_customer_service_status
    ON bridge_customer_service(service_code, service_status);
