-- Data-quality checks on customers_clean. Run with `python -m src.db check`.
-- Each query returns one row; `python -m src.db check` also compares the table with data/processed/clean.csv.

-- name: row count and distinct customers
SELECT COUNT(*) AS total_rows, COUNT(DISTINCT customer_id) AS distinct_customers FROM customers_clean;

-- name: churn count and rate
SELECT SUM(churn_90d) AS churned, ROUND(AVG(churn_90d), 4) AS churn_rate FROM customers_clean;

-- name: invalid values (all should be 0)
SELECT
    SUM(CASE WHEN age < 18 THEN 1 ELSE 0 END) AS age_under_18,
    SUM(CASE WHEN annual_income_inr < 0 OR monthly_spend_inr < 0 OR average_balance_inr < 0 THEN 1 ELSE 0 END) AS negative_money,
    SUM(CASE WHEN churn_90d NOT IN (0, 1) THEN 1 ELSE 0 END) AS bad_target,
    SUM(CASE WHEN risk_segment NOT IN ('Low', 'Medium', 'High') THEN 1 ELSE 0 END) AS bad_risk_segment
FROM customers_clean;

-- name: category values present
SELECT region, COUNT(*) AS customers FROM customers_clean GROUP BY region ORDER BY customers DESC;
