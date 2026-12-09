import numpy as np
import pandas as pd

from src.config import CATEGORICAL, TARGET
from src.data_cleaning import (
    CAP_K,
    MONEY_COLS,
    UNKNOWN,
    clean,
    iqr_bounds,
    remove_duplicates,
)


def make_frame(n=40):
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "customer_id": [f"FS{i}" for i in range(n)],
            "age": rng.integers(20, 60, n).astype(float),
            "region": rng.choice(["Metro", "Tier 1", "Tier 2", "Rural"], n),
            "employment_type": rng.choice(["Salaried", "Student"], n),
            "annual_income_inr": rng.normal(50000, 5000, n),
            "account_tenure_months": rng.integers(1, 72, n),
            "app_plan": rng.choice(["Basic", "Plus"], n),
            "risk_segment": rng.choice(["Low", "High"], n),
            "monthly_transactions": rng.integers(0, 20, n),
            "monthly_spend_inr": rng.normal(700, 100, n),
            "average_balance_inr": rng.normal(7000, 800, n),
            "failed_payments_6m": rng.integers(0, 3, n).astype(float),
            "support_tickets_6m": rng.integers(0, 3, n),
            "days_since_last_login": rng.integers(0, 30, n).astype(float),
            "has_savings_goal": rng.integers(0, 2, n),
            "auto_save_enabled": rng.integers(0, 2, n),
            TARGET: rng.integers(0, 2, n),
        }
    )
    return df


def test_invalid_values_become_missing_then_imputed():
    df = make_frame()
    df.loc[0, "age"] = 0
    df.loc[1, "age"] = 125
    df.loc[2, "days_since_last_login"] = 999
    validated, cleaned, summary = clean(df)
    assert np.isnan(validated.loc[0, "age"]) and np.isnan(validated.loc[1, "age"])
    assert np.isnan(validated.loc[2, "days_since_last_login"])
    assert cleaned["age"].between(18, 100).all()
    assert cleaned["days_since_last_login"].max() <= 365
    assert summary["invalid_values_set_to_missing"]["age outside 18-100"] == 2


def test_no_missing_after_cleaning_and_categoricals_unknown():
    df = make_frame()
    df.loc[3, "employment_type"] = np.nan
    df.loc[4, "annual_income_inr"] = np.nan
    df.loc[5, "failed_payments_6m"] = np.nan
    _, cleaned, summary = clean(df)
    assert cleaned.isna().sum().sum() == 0
    assert cleaned.loc[3, "employment_type"] == UNKNOWN
    assert summary["missing_after_cleaning"] == 0
    assert cleaned["failed_payments_6m"].dtype == "int64"


def test_validated_keeps_missing_for_model_pipeline():
    df = make_frame()
    df.loc[4, "annual_income_inr"] = np.nan
    validated, cleaned, _ = clean(df)
    assert validated["annual_income_inr"].isna().sum() == 1
    assert len(validated) == len(cleaned)


def test_duplicates_removed():
    df = make_frame()
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    deduped, counts = remove_duplicates(df)
    assert len(deduped) == 40 and counts["duplicate_rows"] == 1


def test_extreme_money_outliers_are_capped_not_dropped():
    df = make_frame()
    df.loc[0, "annual_income_inr"] = 5_000_000
    _, cleaned, summary = clean(df)
    _, hi = iqr_bounds(df["annual_income_inr"], CAP_K)
    assert len(cleaned) == len(df)
    assert cleaned["annual_income_inr"].max() <= hi + 1e-6
    assert summary["capped_extreme_outliers_iqr_3"]["annual_income_inr"]["rows_capped"] >= 1
    assert set(MONEY_COLS) == set(summary["capped_extreme_outliers_iqr_3"])


def test_target_and_categories_preserved():
    df = make_frame()
    _, cleaned, summary = clean(df)
    assert set(cleaned[TARGET].unique()) <= {0, 1}
    for col in CATEGORICAL:
        assert cleaned[col].notna().all()
    assert summary["rows_in"] == summary["rows_out"] == 40
