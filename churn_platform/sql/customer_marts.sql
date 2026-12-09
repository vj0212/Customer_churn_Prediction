-- Standalone training-compatible and scoring-only views with clear label separation.
CREATE VIEW IF NOT EXISTS v_services_wide AS
SELECT
    customer_id,
    MAX(CASE WHEN service_code='PhoneService' THEN service_status END) AS PhoneService,
    MAX(CASE WHEN service_code='MultipleLines' THEN service_status END) AS MultipleLines,
    MAX(CASE WHEN service_code='InternetService' THEN service_status END) AS InternetService,
    MAX(CASE WHEN service_code='OnlineSecurity' THEN service_status END) AS OnlineSecurity,
    MAX(CASE WHEN service_code='OnlineBackup' THEN service_status END) AS OnlineBackup,
    MAX(CASE WHEN service_code='DeviceProtection' THEN service_status END) AS DeviceProtection,
    MAX(CASE WHEN service_code='TechSupport' THEN service_status END) AS TechSupport,
    MAX(CASE WHEN service_code='StreamingTV' THEN service_status END) AS StreamingTV,
    MAX(CASE WHEN service_code='StreamingMovies' THEN service_status END) AS StreamingMovies
FROM bridge_customer_service
GROUP BY customer_id;

CREATE VIEW IF NOT EXISTS v_customer_scoring_input AS
SELECT c.customer_id AS customerID,
    c.gender AS gender,
    c.senior_citizen AS SeniorCitizen,
    c.partner AS Partner,
    c.dependents AS Dependents,
    f.tenure_months AS tenure,
    s.PhoneService, s.MultipleLines, s.InternetService,
    s.OnlineSecurity, s.OnlineBackup, s.DeviceProtection,
    s.TechSupport, s.StreamingTV, s.StreamingMovies,
    p.contract AS Contract,
    p.paperless_billing AS PaperlessBilling,
    p.payment_method AS PaymentMethod,
    f.monthly_charges AS MonthlyCharges,
    f.total_charges AS TotalCharges
FROM dim_customer c
JOIN fact_subscription_snapshot f ON f.customer_id = c.customer_id
JOIN dim_billing_plan p ON p.plan_id = f.plan_id
JOIN v_services_wide s ON s.customer_id = c.customer_id;

-- Model input includes labels only for offline training/evaluation.
CREATE VIEW IF NOT EXISTS v_customer_model_input AS
SELECT s.*,
    CASE WHEN l.churned = 1 THEN 'Yes' ELSE 'No' END AS Churn
FROM v_customer_scoring_input s
JOIN fact_churn_label l ON l.customer_id = s.customerID;

-- Auditable SQL feature mart. No labels or future data in this view.
-- HistoricalRevenueProxy is current monthly charges × tenure, not true CLV.
CREATE VIEW IF NOT EXISTS v_customer_intelligence AS
SELECT s.customerID,
    s.tenure,
    s.MonthlyCharges,
    s.Contract,
    CASE WHEN s.tenure <= 6 THEN 'New'
         WHEN s.tenure <= 24 THEN 'Mid'
         ELSE 'Loyal' END AS TenureSegment,
    CASE
      WHEN s.Contract='Month-to-month' AND s.tenure <= 6 THEN 'New monthly contract'
      WHEN s.Contract='Month-to-month' AND s.tenure <= 24 THEN 'Mid monthly contract'
      WHEN s.Contract='Month-to-month' THEN 'Loyal monthly contract'
      ELSE 'Fixed-term contract'
    END AS retention_cohort,
    (
      CASE WHEN s.PhoneService='Yes' THEN 1 ELSE 0 END +
      CASE WHEN s.MultipleLines='Yes' THEN 1 ELSE 0 END +
      CASE WHEN s.InternetService IN ('DSL', 'Fiber optic') THEN 1 ELSE 0 END +
      CASE WHEN s.OnlineSecurity='Yes' THEN 1 ELSE 0 END +
      CASE WHEN s.OnlineBackup='Yes' THEN 1 ELSE 0 END +
      CASE WHEN s.DeviceProtection='Yes' THEN 1 ELSE 0 END +
      CASE WHEN s.TechSupport='Yes' THEN 1 ELSE 0 END +
      CASE WHEN s.StreamingTV='Yes' THEN 1 ELSE 0 END +
      CASE WHEN s.StreamingMovies='Yes' THEN 1 ELSE 0 END
    ) AS ServiceCount,
    s.MonthlyCharges * s.tenure AS HistoricalRevenueProxy
FROM v_customer_scoring_input s;

-- Observed historic labels appear ONLY in the reporting mart, never features.
-- Minimum cohort size avoids highlighting statistically tiny groups.
CREATE VIEW IF NOT EXISTS v_observed_churn_cohorts AS
SELECT m.retention_cohort,
    COUNT(*) AS customers,
    SUM(l.churned) AS observed_churners,
    ROUND(1.0 * SUM(l.churned) / COUNT(*), 6) AS observed_churn_rate,
    ROUND(AVG(m.MonthlyCharges), 2) AS avg_monthly_charges,
    ROUND(AVG(m.ServiceCount), 3) AS avg_active_services,
    ROUND(SUM(m.HistoricalRevenueProxy), 2) AS total_historical_revenue_proxy
FROM v_customer_intelligence m
JOIN fact_churn_label l ON l.customer_id = m.customerID
GROUP BY m.retention_cohort
HAVING COUNT(*) >= 30;
