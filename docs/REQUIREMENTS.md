# Requirements (from the course requirement document "FINTECH")

Summary of the project brief given by the course (read 2026-12-08).

## Title
FinTech Savings Account Dormancy and Customer Churn Prediction Using Machine Learning

## Goal
Predict whether a customer is likely to churn within the next 90 days from historical customer data.
Target `churn_90d`: 1 = churned within 90 days, 0 = not churned.

## Data
- 100,000 customer records, provided by the course (not redistributed in this repository; see `data/sample/sample_500.csv` for the format).
- Columns: customer_id, age, region, employment_type, annual_income_inr, account_tenure_months,
  app_plan, risk_segment, monthly_transactions, monthly_spend_inr, average_balance_inr,
  failed_payments_6m, support_tickets_6m, days_since_last_login, has_savings_goal (1/0),
  auto_save_enabled (1/0), churn_90d.

## Required approach
1. Data collection: load the 100,000 records, understand features, identify the target.
2. Cleaning/preprocessing: missing values, duplicates, invalid/inconsistent data, data types and categories, outliers with the IQR method.
3. EDA: overall churn rate, demographics and account traits, balances/transactions/engagement, churned vs non-churned, charts and correlation.
4. Feature engineering: select features, One-Hot Encoding, StandardScaler where required, split X and y, check class imbalance.
5. Train-test split: 80:20, stratified.
6. Models: Logistic Regression, Random Forest Classifier, Extra Trees Classifier, with preprocessing pipelines.
7. Evaluation: Accuracy, Precision, Recall, F1-score, ROC-AUC, PR-AUC; confusion matrix.
8. Threshold optimization: test thresholds, balance retention opportunity vs cost of unnecessary campaigns, select the threshold on validation data before final test evaluation.
9. Risk prediction: churn probabilities, High/Medium/Low risk categories, customer-level risk report, export to CSV.
10. Business insights and recommendations.
11. Final conclusion: compare models, choose one, summarize.

## Grading (100%)
| Area | % |
|---|---|
| Data Cleaning & Preprocessing | 15 |
| Exploratory Data Analysis | 15 |
| Feature Engineering & Data Preparation | 10 |
| Machine Learning Model Development | 20 |
| Model Evaluation & Optimization | 15 |
| Business Insights & Recommendations | 10 |
| Streamlit Deployment | 10 |
| Documentation & Project Presentation | 5 |

## Deliverables
- Source code: Python scripts for EDA, preprocessing, ML modeling
- SQL database: cleaned dataset stored in MySQL
- Streamlit: interactive app (enter customer details, show churn probability and risk category, visualizations and insights, runs without errors)
- Documentation: detailed project report
