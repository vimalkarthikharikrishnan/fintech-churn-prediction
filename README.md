# FinTech Savings Account Dormancy and Customer Churn Prediction

Machine-learning project that predicts whether a savings-account customer will churn (become inactive) within the next 90 days,
using 100,000 customer records (5% churn). It covers data cleaning, EDA with statistical tests, a leakage-free preprocessing pipeline,
three models, threshold selection, customer risk bands, a MySQL copy of the cleaned data and a Streamlit app.

**Run the app:** `streamlit run app/streamlit_app.py` (see Quick start below). It loads only the saved model and result files.

## Results at a glance
| | |
|---|---|
| Final model | Logistic Regression (class-weighted), chosen over Random Forest and Extra Trees on cross-validated PR-AUC |
| Cross-validation (training rows) | PR-AUC 0.187, ROC-AUC 0.737 (a model with no skill scores 0.05 on PR-AUC) |
| Test rows, scored once, threshold 0.7305 | precision 0.214, recall 0.283, F1 0.244, ROC-AUC 0.739, PR-AUC 0.192 |
| Risk bands (observed churn, all customers) | High 21.6% (6.4% of customers), Medium 7.3% (24.8%), Low 2.6% (68.9%) |
| Main drivers | failed payments, account tenure, support tickets, days since last login, auto-save |

The model ranks customers better than chance but is not a precise predictor: most flagged customers would not have churned, and most churners are not flagged.
The score is a ranking score, not a probability. Details and intervals are in the sections below.

## Quick start
**Run the app** (needs only the saved model and result files in this repo):
```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

**Reproduce everything** (the course dataset is not included here; place its CSV in `data/raw/`, see "Data" below):
```
pip install -r requirements-dev.txt
python -m src.data_cleaning      # data/processed/validated.csv and clean.csv, reports/cleaning_summary.json
python -m src.train              # models/churn_model.joblib, models/model_info.json (about 4 minutes)
python -m src.evaluate           # threshold, test metrics, importance, threshold table (about 25 seconds)
python -m src.predict            # risk bands and reports/predictions/customer_risk.csv, one row per customer (committed, 7 MB)
python -m src.chart_data         # small CSV files in reports/chart_data/ that the app's interactive charts read (committed, 60 KB)
python -m pytest                  # 71 tests
```
The notebooks in `notebooks/` tell the story of each step; run them top to bottom with Jupyter (`jupyter nbconvert --to notebook --execute --inplace notebooks/NN_name.ipynb`).
MySQL (optional, local): copy `.env.example` to `.env`, type your own passwords, then `docker compose up -d` and `python -m src.db load` (see the MySQL section).

## Data
The 100,000-row dataset comes from the course and is not redistributed here (the CSV files in `data/raw/` and `data/processed/` are git-ignored).
`data/sample/sample_500.csv` is a 500-row stratified sample of the raw file (same columns, 5% churn) that shows the format; `python -m src.make_sample` recreates it.
Columns: `customer_id`, `age`, `region`, `employment_type`, `annual_income_inr`, `account_tenure_months`, `app_plan`, `risk_segment`, `monthly_transactions`,
`monthly_spend_inr`, `average_balance_inr`, `failed_payments_6m`, `support_tickets_6m`, `days_since_last_login`, `has_savings_goal`, `auto_save_enabled`, and the target `churn_90d`.

## Project layout
```
app/          Streamlit app (layout only)
src/          cleaning, EDA and tests, features, training, evaluation, risk scoring, MySQL and app helpers
notebooks/    01 cleaning, 02 EDA and tests, 03 features, 04 models, 05 evaluation, 06 risk scoring
models/       saved model (about 3 KB), thresholds and risk-band cut-offs
reports/      figures, chart_data (behind the app's interactive charts), metrics, threshold table (customer_risk.csv is the 100,000-row customer-level risk report)
sql/          MySQL schema, checks and sample queries
data/sample/  500-row sample
tests/        71 tests
```

## Why these choices
| Choice | Reason |
|---|---|
| Stratified 80:20 split before anything is learned | Keeps 5% churn in both parts; the test rows stay untouched until the end |
| Preprocessing inside one pipeline, fitted on training rows only | No leakage from test or validation rows into medians, fences, scaling or categories |
| Cap outliers at 3 x IQR instead of dropping rows | Keeps every customer; extreme values distort scaling and linear models |
| `days_since_last_login` also capped | Gaps of 180, 240 and 365 days (41 customers, possibly placeholder codes, unconfirmed) pushed Logistic Regression scores to about 1.0; capping fixed that and raised cross-validated PR-AUC from 0.177 to 0.187 |
| Class weights, not SMOTE or undersampling | Uses all real customers and is learned inside each fold; resampling was not run (reasoning only) |
| PR-AUC, recall and F1 as headline metrics | With 5% churn, accuracy would reward predicting nobody (95% accurate) |
| Logistic Regression as the base and final model | Best PR-AUC and ROC-AUC in cross-validation, no over-fitting, explainable, tiny to deploy; the tuned forests over-fit |
| Threshold chosen on out-of-fold training predictions (maximum F1) | No test peeking; F1 needs no cost assumptions, and the cost ratios shown are illustrative because no real costs were given |
| Risk bands report observed churn per band | The score is not a probability (average score 0.42 against 5% real churn), so claiming "78% chance" would be wrong |
| App needs no database | Streamlit Community Cloud cannot reach a local MySQL; MySQL holds the cleaned data and SQL checks for the project report |

## Limitations
- The signal is weak: PR-AUC 0.19 against 0.05 for no skill, and 95% intervals on the test metrics are wide (recall 0.25 to 0.31) because only 1,000 test customers churned.
- Associations are not causes: a failed payment may be a symptom of leaving. The suggestions in the app and notebooks are recommendations, not tested interventions.
- When `days_since_last_login` was measured relative to the 90-day window is unconfirmed.
- All results use a single course dataset and one random split; nothing here has been checked on new customers.

## Project phases
| # | Phase | Where |
|---|---|---|
| 1 | Load and clean | `notebooks/01_cleaning.ipynb`, `src/data_cleaning.py` |
| 2 | EDA and significance tests | `notebooks/02_eda_and_stats.ipynb`, `src/eda.py`, `src/stats_tests.py` |
| 3 | Features and split | `notebooks/03_features_and_split.ipynb`, `src/features.py` |
| 4 | Models | `notebooks/04_modeling.ipynb`, `src/train.py` |
| 5 | Evaluation and threshold | `notebooks/05_evaluation.ipynb`, `src/evaluate.py` |
| 6 | Risk scoring | `notebooks/06_risk_scoring.ipynb`, `src/predict.py` |
| 7 | MySQL | `sql/`, `src/db.py` |
| 8 | Streamlit app | `app/streamlit_app.py`, `src/app_logic.py` |

# Details by phase

## Data cleaning at a glance (Phase 1)
- 100,000 rows, 17 columns, no duplicates; churn rate is 5% (5,000 churned), so the project uses Recall, F1 and PR-AUC rather than accuracy alone.
- Invalid values (age 0, 110, 125; `days_since_last_login` = 999) are set to missing and filled with the median.
- Missing values: median for numeric columns, an `Unknown` category for `employment_type` and `app_plan`.
- Outliers are found with the IQR method; only income, spend and balance are capped (at 3 x IQR), so no rows are lost.
- Details and evidence: `notebooks/01_cleaning.ipynb`, code in `src/data_cleaning.py`, counts in `reports/cleaning_summary.json`.

## EDA and statistical tests at a glance (Phase 2)
- Churn is driven by payment failures (3.5% churn with none, 24.7% with three or more), support tickets (3.6% to 17.5%), short tenure (9.2% in the first 6 months, 2.7% after 4 years), the High-risk segment (12.3% against 3.5% for Low) and long gaps since last login (4.0% within a week, 11.6% at 31-60 days).
- Age, region, employment type, annual income and average balance show no significant link to churn on their own.
- Tests: chi-square for categories and Mann-Whitney U for skewed numeric features, Bonferroni-corrected; 10 of 15 features are significant, but only five have even a small effect, so no single feature predicts churn well.
- No feature looks like a data leak (highest single-feature AUC is 0.64).
- Details: `notebooks/02_eda_and_stats.ipynb`, code in `src/eda.py` and `src/stats_tests.py`, test table in `reports/stat_tests_results.csv`, 17 figures in `reports/figures/`.

## Features and split at a glance (Phase 3)
- Only 5% of customers churn (about 19 non-churners per churner), so accuracy is misleading: a model that predicts "nobody churns" is 95% accurate. Headline metrics will be Recall, F1 and PR-AUC.
- Stratified 80:20 split (80,000 train / 20,000 test, 5.0% churn in both) done before anything is learned from the data.
- One pipeline (`src/features.py`), fitted on training rows only: cap outliers (income, spend, balance and days since last login) at 3 x IQR, median-impute, scale numbers, impute `Unknown` and one-hot encode categories. 15 inputs become 28 model features.
- Missing `employment_type` carries a little signal (3.6% churn against 5.0%), kept as an `Unknown` category.
- Imbalance handled with class weights inside the models. In a quick Logistic Regression check on training rows at the 0.5 cut-off, recall rose from 2% to 64% (precision fell from 64% to 10%), while ROC-AUC stayed about 0.73. The threshold is tuned later (Phase 5).
- Details: `notebooks/03_features_and_split.ipynb`, code in `src/features.py`, figure `reports/figures/03_class_weights_comparison.png`.

## Models at a glance (Phase 4)
- Three pipelines (preprocessing + model), all with class weights: Logistic Regression (base model), Random Forest and Extra Trees. 5-fold stratified cross-validation on the 80% training rows; the test rows are not used until Phase 5.
- Headline metric: PR-AUC (a model with no skill scores 0.05). Small grid search per model.

| Model (tuned) | PR-AUC | ROC-AUC |
|---|---|---|
| Logistic Regression | 0.187 | 0.737 |
| Random Forest | 0.164 | 0.725 |
| Extra Trees | 0.166 | 0.725 |

- Final model: **Logistic Regression** (`C=0.01`, which scores the same as the default `C=1`: 0.1868 against 0.1867): best on both metrics, no over-fitting (tuned Random Forest scores 0.233 on its training folds against 0.164 on validation folds), explainable, and the saved file is about 3 KB. The lead over the tree models is about 0.021 to 0.023 PR-AUC, roughly 3 to 6 times the fold-to-fold spread.
- Retrain and re-score everything: `python -m src.train` (about 4 minutes). Saves `models/churn_model.joblib` and `models/model_info.json`, and writes `reports/model_comparison.csv`.
- Details: `notebooks/04_modeling.ipynb`, code in `src/train.py`, figure `reports/figures/04_model_comparison.png`.

## Evaluation at a glance (Phase 5)
- Order of work: out-of-fold predictions on the training rows, threshold chosen there (highest F1 = 0.73), then the 20% test rows scored once with the saved model.
- Test results at that threshold (20,000 customers, 1,000 churners):

| Metric | Value | 95% interval |
|---|---|---|
| Accuracy | 0.912 | 0.908 to 0.916 |
| Precision | 0.214 | 0.191 to 0.234 |
| Recall | 0.283 | 0.254 to 0.310 |
| F1 | 0.244 | 0.220 to 0.266 |
| ROC-AUC | 0.739 | 0.723 to 0.755 |
| PR-AUC | 0.192 | 0.168 to 0.218 |

- Test scores match cross-validation (ROC-AUC 0.737, PR-AUC 0.187), so no over-fitting. At the default 0.5 threshold, recall is 0.64 but precision only 0.10 and F1 0.17.
- Logistic Regression stays the final model: at each model's own best threshold it is ahead of Random Forest and Extra Trees by about 0.015 to 0.016 F1 (paired bootstrap interval excludes zero).
- The score ranks customers usefully: the top 10% of scores hold 36% of churners (17.8% churn against 5.0% overall), the top 20% hold 52%.
- The score is **not a probability** (average score 0.42, real churn rate 5%, because class weights inflate scores). The app shows a risk score with the observed churn rate for its band.
- Main drivers: failed payments, account tenure, support tickets, days since last login, auto-save. Age, income, balance, spend, transactions and region add essentially nothing.
- The model supports prioritising customers, not certainty: most flagged customers would not have churned and most churners are missed at this threshold. A cost-based alternative (illustrative ratios only) is in the notebook.
- Details: `notebooks/05_evaluation.ipynb`, code in `src/evaluate.py` and `src/evaluate_plots.py` (`python -m src.evaluate`, about 25 seconds), results in `models/threshold.json`, `reports/test_metrics.json`, `reports/model_comparison_thresholds.csv`, `reports/feature_importance.csv`, and five `05_*` figures in `reports/figures/`.

## Risk scoring at a glance (Phase 6)
- Every customer gets a risk score from a model that never saw them: training customers get out-of-fold scores, test customers get the final model's score. Bands: **High** = score at or above the F1 threshold (0.7305), **Medium** = 0.5 up to that, **Low** = below 0.5.
- Observed churn by band (all 100,000 customers): High 21.6% (6.4% of customers), Medium 7.3% (24.8%), Low 2.6% (68.9%). High holds about 28% of all churners and Low still holds about 36%, so a Low customer is less likely to churn, not safe.
- `churn_probability` is the model's probability output. Because churners are weighted up in training it runs high (average 0.42 against 5% real churn), so use it to rank customers and quote the observed churn rate of the band, never "78% chance of leaving".
- `reports/predictions/customer_risk.csv` (generated by `python -m src.predict`, committed so reviewers can open it): `customer_id`, `split`, `churn_probability`, `risk_band`, `flagged`, `top_drivers` (up to three inputs pushing that customer's risk up, from the Logistic Regression contributions). The churn label and input values are not exported, so the repo does not republish the course dataset.
- Finding: customers with a login gap above 90 days (41 in total, values only 180, 240 or 365, possibly a placeholder code, unconfirmed) got saturated scores near 1.0, so `days_since_last_login` is now capped at 3 x IQR inside the pipeline (`clean.csv` is unchanged). Cross-validated PR-AUC rose from 0.177 to 0.187.
- Score customers: `python -m src.predict` (about 2 seconds after `src.train` and `src.evaluate`); one customer in code: `predict_one` in `src/predict.py`.
- Details: `notebooks/06_risk_scoring.ipynb`, code in `src/predict.py` and `src/risk_plots.py`, figure `reports/figures/06_risk_bands.png`, `models/risk_bands.json`, `reports/risk_summary.json`.

## MySQL at a glance (Phase 7)
- The cleaned data (`data/processed/clean.csv`, 100,000 rows) is stored in a local MySQL 8.4 container (`docker-compose.yml`, bound to 127.0.0.1, data kept in a named volume). It is not deployed publicly; the Streamlit app uses the saved model, not the database.
- `sql/schema.sql`: table `customers_clean` with a primary key on `customer_id`, `CHECK` constraints (age 18+, no negative money or counts, 0/1 flags, valid region and risk segment) and indexes on churn, region and risk segment. Re-running it drops and recreates the table.
- `src/db.py`: connection from `.env` (the password is never printed), `load` (one transaction, 5,000 rows per insert, all rows or none), `check` (runs `sql/checks.sql` and compares row count, ids, churners and every column with the CSV), `queries` (runs `sql/queries.sql`).
- Setup (you type the passwords yourself): copy `.env.example` to `.env`, fill in `MYSQL_PASSWORD` and `MYSQL_ROOT_PASSWORD`, then:

```
docker compose up -d
python -m src.db load
python -m src.db check
python -m src.db queries
```

- Tested on SQLite with `tests/test_db.py` (load, duplicate and invalid-value rejection, tamper detection, query files). Run against the real MySQL 8.4 container on 2026-12-10: 100,000 rows loaded, 100,000 distinct customers, 5,000 churned (0.05), 0 invalid values, every column equal to `clean.csv`, "all checks passed". The full output is in [`docs/mysql_check_output.txt`](docs/mysql_check_output.txt).
- PostgreSQL (optional): the same schema, checks and queries also ran on PostgreSQL 16 (100,000 rows loaded, every check passed, all queries returned the same results). Set `DB_KIND=postgresql` and the `POSTGRES_*` lines shown in `.env.example` (add `POSTGRES_SSLMODE=require` for a cloud database such as Neon), then use the same three commands. MySQL stays the primary target.
- Instead of a separate `load_clean.sql` (`LOAD DATA LOCAL INFILE` needs a server flag), the load is done by `src/db.py`, which is simpler to test.

## Streamlit app at a glance (Phase 8)
- Run: `streamlit run app/streamlit_app.py` from the project root. The app loads the saved model and result files only: no training, no database.
- **Score a customer**: a form with the 15 model inputs, starting from a typical customer. It shows the risk score, the Low / Medium / High band, the observed churn rate of that band in the dataset, and up to three inputs pushing the score up. The score is labelled a ranking score, not a probability.
- **Threshold trade-off**: a slider for the flag threshold (default: the F1 threshold) showing, for 10,000 customers, how many are flagged, how many churners are caught and how many flagged customers would churn. Figures come from out-of-fold predictions on the training rows (`reports/threshold_table.csv`, written by `python -m src.evaluate`).
- **Charts**: the EDA, model and evaluation figures from `reports/figures/`.
- **Insights**: test-set metrics with 95% intervals, observed churn by band, permutation importance, and suggestions marked as recommendations, not tested facts. All numbers are read from the saved result files, so they cannot drift from the notebooks.
- Code: `app/streamlit_app.py` (layout only), `src/app_logic.py` (inputs, wording, loading), tests in `tests/test_app_logic.py` and `tests/test_app.py` (the app is run headless with Streamlit's `AppTest`, including a high-risk customer and the slider).
- `requirements.txt` pins `streamlit==1.68.0` (the app uses `width="stretch"`, which needs 1.50 or newer).
