-- One row per customer; no fictitious timestamps or billing transactions.
-- churn is retained ONLY as a separate evaluation label. Never train on it.
SELECT
    c.customer_id,
    c.gender,
    c.senior_citizen,
    c.partner,
    c.dependents,
    s.tenure_months,
    s.contract_type,
    s.paperless_billing,
    s.payment_method,
    b.monthly_charges,
    b.total_charges,
    CASE WHEN s.tenure_months = 0 AND b.total_charges IS NULL
         THEN 0 ELSE b.total_charges END AS total_charges_zero_tenure_adjusted,
    (b.monthly_charges * s.tenure_months) AS historical_revenue_proxy,
    CAST(v.phone_service = 'Yes' AS INTEGER) +
    CAST(v.multiple_lines = 'Yes' AS INTEGER) +
    CAST(v.internet_service IN ('DSL','Fiber optic') AS INTEGER) +
    CAST(v.online_security = 'Yes' AS INTEGER) +
    CAST(v.online_backup = 'Yes' AS INTEGER) +
    CAST(v.device_protection = 'Yes' AS INTEGER) +
    CAST(v.tech_support = 'Yes' AS INTEGER) +
    CAST(v.streaming_tv = 'Yes' AS INTEGER) +
    CAST(v.streaming_movies = 'Yes' AS INTEGER) AS service_count,
    CASE WHEN s.tenure_months <= 6 THEN 'New'
         WHEN s.tenure_months <= 24 THEN 'Mid'
         ELSE 'Loyal' END AS tenure_segment,
    CASE WHEN s.tenure_months > 0 AND b.total_charges > 0
         THEN b.monthly_charges * s.tenure_months / b.total_charges
         ELSE NULL END AS spending_ratio,
    CASE WHEN s.contract_type = 'Month-to-month' THEN 1 ELSE 0 END AS month_to_month,
    s.churn
FROM customers c
INNER JOIN subscriptions s USING (customer_id)
INNER JOIN billing_snapshot b USING (customer_id)
INNER JOIN services_snapshot v USING (customer_id)
ORDER BY c.customer_id
