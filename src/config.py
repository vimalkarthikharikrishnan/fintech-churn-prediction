"""Shared paths and column definitions (column names come from the requirement document)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_SAMPLE = ROOT / "data" / "sample"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
PREDICTIONS_DIR = REPORTS_DIR / "predictions"

CLEAN_CSV = DATA_PROCESSED / "clean.csv"
SAMPLE_CSV = DATA_SAMPLE / "sample_500.csv"

TARGET = "churn_90d"
ID_COL = "customer_id"

CATEGORICAL = ["region", "employment_type", "app_plan", "risk_segment"]
BINARY = ["has_savings_goal", "auto_save_enabled"]
NUMERIC = [
    "age",
    "annual_income_inr",
    "account_tenure_months",
    "monthly_transactions",
    "monthly_spend_inr",
    "average_balance_inr",
    "failed_payments_6m",
    "support_tickets_6m",
    "days_since_last_login",
]

RANDOM_STATE = 42
TEST_SIZE = 0.2
