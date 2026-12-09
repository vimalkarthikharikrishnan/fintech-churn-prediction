-- Sample analysis queries on customers_clean (the same questions as Phase 2, answered in SQL).
-- Run with `python -m src.db queries`.

-- name: overall churn rate
SELECT COUNT(*) AS customers, SUM(churn_90d) AS churned, ROUND(100 * AVG(churn_90d), 2) AS churn_pct
FROM customers_clean;

-- name: churn by risk segment
SELECT risk_segment, COUNT(*) AS customers, ROUND(100 * AVG(churn_90d), 2) AS churn_pct
FROM customers_clean
GROUP BY risk_segment
ORDER BY churn_pct DESC;

-- name: churn by number of failed payments (6 months)
SELECT failed_payments_6m, COUNT(*) AS customers, ROUND(100 * AVG(churn_90d), 2) AS churn_pct
FROM customers_clean
GROUP BY failed_payments_6m
ORDER BY failed_payments_6m;

-- name: churn by tenure band
SELECT
    CASE
        WHEN account_tenure_months <= 12 THEN '1) 12 months or less'
        WHEN account_tenure_months <= 36 THEN '2) 13 to 36 months'
        ELSE '3) over 36 months'
    END AS tenure_band,
    COUNT(*) AS customers,
    ROUND(100 * AVG(churn_90d), 2) AS churn_pct
FROM customers_clean
GROUP BY tenure_band
ORDER BY tenure_band;

-- name: auto-save and support tickets together
SELECT auto_save_enabled, CASE WHEN support_tickets_6m >= 2 THEN '2 or more tickets' ELSE '0-1 tickets' END AS tickets,
       COUNT(*) AS customers, ROUND(100 * AVG(churn_90d), 2) AS churn_pct
FROM customers_clean
GROUP BY auto_save_enabled, tickets
ORDER BY auto_save_enabled, tickets;

-- name: average profile of churned and retained customers
SELECT churn_90d, COUNT(*) AS customers,
       ROUND(AVG(account_tenure_months), 1) AS avg_tenure_months,
       ROUND(AVG(failed_payments_6m), 2) AS avg_failed_payments,
       ROUND(AVG(support_tickets_6m), 2) AS avg_tickets,
       ROUND(AVG(days_since_last_login), 1) AS avg_days_since_login
FROM customers_clean
GROUP BY churn_90d;
