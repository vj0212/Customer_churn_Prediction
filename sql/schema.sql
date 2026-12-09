-- Relational representation of the cross-sectional IBM Telco source.
-- Each source record is ONE customer snapshot. These are not event tables.
CREATE TABLE customers (
    customer_id TEXT PRIMARY KEY,
    gender TEXT NOT NULL,
    senior_citizen INTEGER NOT NULL CHECK(senior_citizen IN (0,1)),
    partner TEXT NOT NULL,
    dependents TEXT NOT NULL
);
CREATE TABLE subscriptions (
    customer_id TEXT PRIMARY KEY REFERENCES customers(customer_id),
    tenure_months INTEGER NOT NULL CHECK (tenure_months BETWEEN 0 AND 72),
    contract_type TEXT NOT NULL,
    paperless_billing TEXT NOT NULL,
    payment_method TEXT NOT NULL,
    churn INTEGER NOT NULL CHECK (churn IN (0,1))
);
CREATE TABLE billing_snapshot (
    customer_id TEXT PRIMARY KEY REFERENCES customers(customer_id),
    monthly_charges REAL NOT NULL CHECK (monthly_charges >= 0),
    total_charges REAL CHECK (total_charges >= 0)
);
CREATE TABLE services_snapshot (
    customer_id TEXT PRIMARY KEY REFERENCES customers(customer_id),
    phone_service TEXT NOT NULL,
    multiple_lines TEXT NOT NULL,
    internet_service TEXT NOT NULL,
    online_security TEXT NOT NULL,
    online_backup TEXT NOT NULL,
    device_protection TEXT NOT NULL,
    tech_support TEXT NOT NULL,
    streaming_tv TEXT NOT NULL,
    streaming_movies TEXT NOT NULL
);
