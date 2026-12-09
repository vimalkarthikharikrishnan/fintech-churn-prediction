-- Cleaned customer table (output of Phase 1, data/processed/clean.csv).
-- Re-running this file drops and recreates the table; load it again with `python -m src.db load`.
-- Written to run on MySQL 8 (the target) and on SQLite (used by the unit tests).

DROP TABLE IF EXISTS customers_clean;

CREATE TABLE customers_clean (
    customer_id            CHAR(8)        NOT NULL PRIMARY KEY,
    age                    SMALLINT       NOT NULL CHECK (age BETWEEN 18 AND 100),
    region                 VARCHAR(10)    NOT NULL CHECK (region IN ('Metro', 'Tier 1', 'Tier 2', 'Rural')),
    employment_type        VARCHAR(15)    NOT NULL,
    annual_income_inr      DECIMAL(12, 2) NOT NULL CHECK (annual_income_inr >= 0),
    account_tenure_months  SMALLINT       NOT NULL CHECK (account_tenure_months >= 0),
    app_plan               VARCHAR(10)    NOT NULL,
    risk_segment           VARCHAR(10)    NOT NULL CHECK (risk_segment IN ('Low', 'Medium', 'High')),
    monthly_transactions   SMALLINT       NOT NULL CHECK (monthly_transactions >= 0),
    monthly_spend_inr      DECIMAL(12, 2) NOT NULL CHECK (monthly_spend_inr >= 0),
    average_balance_inr    DECIMAL(12, 2) NOT NULL CHECK (average_balance_inr >= 0),
    failed_payments_6m     SMALLINT       NOT NULL CHECK (failed_payments_6m >= 0),
    support_tickets_6m     SMALLINT       NOT NULL CHECK (support_tickets_6m >= 0),
    days_since_last_login  SMALLINT       NOT NULL CHECK (days_since_last_login >= 0),
    has_savings_goal       SMALLINT       NOT NULL CHECK (has_savings_goal IN (0, 1)),
    auto_save_enabled      SMALLINT       NOT NULL CHECK (auto_save_enabled IN (0, 1)),
    churn_90d              SMALLINT       NOT NULL CHECK (churn_90d IN (0, 1))
);

CREATE INDEX idx_customers_churn ON customers_clean (churn_90d);
CREATE INDEX idx_customers_region ON customers_clean (region);
CREATE INDEX idx_customers_risk_segment ON customers_clean (risk_segment);
