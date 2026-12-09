"""Helpers for the Streamlit app (Phase 8): input definitions, wording, and loading of saved results.

Kept out of app/streamlit_app.py so they can be tested without a browser. Nothing here trains or fits anything:
the app only reads the saved model and the result files written in Phases 4-6.
"""
import json

import pandas as pd

from src.config import FIGURES_DIR
from src.evaluate import IMPORTANCE_CSV, TEST_METRICS_JSON, THRESHOLD_JSON, THRESHOLD_TABLE_CSV
from src.features import FEATURES
from src.predict import BAND_ORDER, SUMMARY_JSON

BASE_CHURN_RATE = 0.05  # overall churn rate of the course dataset

# Number inputs: (label, minimum, maximum, default, step, help). Minimum and maximum are the range seen in the data;
# the default is roughly the median customer. The model caps extreme values itself, so large inputs are safe.
NUMBER_INPUTS = {
    "age": ("Age (years)", 18, 75, 36, 1, "Customers in the data are 18 to 75."),
    "annual_income_inr": ("Annual income (INR)", 12_000, 2_500_000, 52_000, 1_000, "Very high incomes are capped by the model."),
    "account_tenure_months": ("Account tenure (months)", 1, 72, 37, 1, "How long the account has been open."),
    "monthly_transactions": ("Transactions per month", 0, 30, 7, 1, ""),
    "monthly_spend_inr": ("Monthly spend (INR)", 40, 25_000, 700, 50, ""),
    "average_balance_inr": ("Average balance (INR)", 900, 800_000, 7_400, 100, ""),
    "failed_payments_6m": ("Failed payments, last 6 months", 0, 10, 0, 1, ""),
    "support_tickets_6m": ("Support tickets, last 6 months", 0, 10, 0, 1, ""),
    "days_since_last_login": ("Days since last login", 0, 365, 9, 1, "The model caps long gaps, so values far above about 40 days score the same."),
}
BINARY_INPUTS = {
    "has_savings_goal": ("Has a savings goal", 0),
    "auto_save_enabled": ("Auto-save is on", 0),
}
CATEGORY_INPUTS = {
    "region": ("Region", ["Metro", "Tier 1", "Tier 2", "Rural"], "Metro"),
    "employment_type": ("Employment type", ["Salaried", "Self-employed", "Gig/Contract", "Student", "Unemployed"], "Salaried"),
    "app_plan": ("App plan", ["Basic", "Plus", "Premium"], "Basic"),
    "risk_segment": ("Risk segment (from the bank's own system)", ["Low", "Medium", "High"], "Medium"),
}

DRIVER_LABELS = {
    "age": "Age",
    "annual_income_inr": "Annual income",
    "account_tenure_months": "Account tenure",
    "monthly_transactions": "Transactions per month",
    "monthly_spend_inr": "Monthly spend",
    "average_balance_inr": "Average balance",
    "failed_payments_6m": "Failed payments",
    "support_tickets_6m": "Support tickets",
    "days_since_last_login": "Days since last login",
    "has_savings_goal": "Savings goal",
    "auto_save_enabled": "Auto-save setting",
    "region": "Region",
    "employment_type": "Employment type",
    "app_plan": "App plan",
    "risk_segment": "Risk segment",
}

# Charts shown in the app: (file, title, what it shows). Captions carry no numbers, so they cannot go out of date.
FIGURES = [
    ("01_class_balance.png", "Class balance", "Share of customers who churned within 90 days."),
    ("02_univariate_numeric.png", "Numeric features", "Distribution of each numeric input."),
    ("02_bivariate_churn_by_category.png", "Churn by category", "Churn rate for each region, employment type, plan and risk segment."),
    ("02_bivariate_failed_payments.png", "Churn by failed payments", "Churn rate as failed payments increase."),
    ("02_bivariate_tenure.png", "Churn by tenure", "Churn rate by account tenure."),
    ("02_multivariate_correlation.png", "Correlations", "How the numeric inputs relate to each other and to churn."),
    ("02_stat_tests_effect_sizes.png", "Statistical tests", "Effect size of each feature on churn."),
    ("04_model_comparison.png", "Model comparison", "Cross-validated scores of the three models and the over-fitting check."),
    ("05_threshold_selection.png", "Choosing the threshold", "Recall, precision and F1 at each threshold on out-of-fold training predictions."),
    ("05_roc_pr_curves.png", "ROC and PR curves", "Ranking quality of the final model on the test rows."),
    ("05_confusion_matrix.png", "Confusion matrices", "Test-row outcomes at the chosen and at the default threshold."),
    ("05_score_groups.png", "Churn by score group", "Observed churn in ten equal groups of test customers ordered by score."),
    ("05_feature_importance.png", "Feature importance", "Model coefficients and permutation importance."),
    ("06_risk_bands.png", "Risk bands", "Observed churn by score range and by Low, Medium and High band."),
]


def build_record(values):
    """Check that a dict holds exactly the 15 model inputs and return it in the model's column order."""
    missing = [c for c in FEATURES if c not in values]
    extra = [c for c in values if c not in FEATURES]
    if missing or extra:
        raise ValueError(f"inputs missing {missing}, unexpected {extra}")
    return {c: values[c] for c in FEATURES}


def default_record():
    """The 'typical customer' the form starts with."""
    values = {name: spec[3] for name, spec in NUMBER_INPUTS.items()}
    values.update({name: spec[1] for name, spec in BINARY_INPUTS.items()})
    values.update({name: spec[2] for name, spec in CATEGORY_INPUTS.items()})
    return build_record(values)


def driver_labels(top_drivers):
    """'failed_payments_6m, auto_save_enabled' -> ['Failed payments', 'Auto-save setting']; 'none' -> []."""
    names = [n.strip() for n in str(top_drivers).split(",") if n.strip() and n.strip() != "none"]
    return [DRIVER_LABELS.get(n, n.replace("_", " ").capitalize()) for n in names]


def band_message(band, observed_rates, overall=BASE_CHURN_RATE):
    """One honest sentence about a band: its observed churn in the dataset, never a probability for this customer."""
    rate = observed_rates[band]
    times = rate / overall
    return (f"Customers in the {band} band churned at {rate:.1%} in our data, against {overall:.0%} for all customers "
            f"({times:.1f} times the average). This is the rate for the group, not a probability for this customer.")


def threshold_row(table, threshold):
    """Row of the threshold table nearest to `threshold`."""
    return table.iloc[(table["threshold"] - threshold).abs().argmin()]


def per_10k(row, base_rate=BASE_CHURN_RATE, customers=10_000):
    """What a threshold means for 10,000 customers, from out-of-fold training results."""
    churners = customers * base_rate
    flagged = customers * row["flagged_share"]
    caught = churners * row["recall"]
    return {"customers": customers, "churners": round(churners), "flagged": round(flagged),
            "churners_caught": round(caught), "flagged_who_would_churn": round(flagged * row["precision"]),
            "churners_missed": round(churners - caught)}


def load_results():
    """Everything the app reads besides the model. Raises FileNotFoundError naming the missing file."""
    for path in (SUMMARY_JSON, TEST_METRICS_JSON, THRESHOLD_JSON, THRESHOLD_TABLE_CSV, IMPORTANCE_CSV):
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run `python -m src.evaluate` and `python -m src.predict` first.")
    summary = json.loads(SUMMARY_JSON.read_text())
    importance = pd.read_csv(IMPORTANCE_CSV)
    return {
        "summary": summary,
        "observed": {b: summary["all_customers"][b]["observed_churn_rate"] for b in BAND_ORDER},
        "test": json.loads(TEST_METRICS_JSON.read_text()),
        "threshold": json.loads(THRESHOLD_JSON.read_text())["threshold"],
        "threshold_table": pd.read_csv(THRESHOLD_TABLE_CSV),
        "permutation": importance[importance["kind"] == "permutation"][["feature", "pr_auc_drop"]].reset_index(drop=True),
        "coefficients": importance[importance["kind"] == "coefficient"][["feature", "coefficient", "odds_ratio"]].reset_index(drop=True),
    }


def available_figures():
    """Figures from FIGURES that exist on disk, as (path, title, caption)."""
    return [(FIGURES_DIR / f, title, caption) for f, title, caption in FIGURES if (FIGURES_DIR / f).exists()]

