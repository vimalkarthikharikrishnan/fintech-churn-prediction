"""Phase 1 - data cleaning.

Run from the project root:
    python -m src.data_cleaning

Outputs
    data/processed/validated.csv   invalid values set to missing, NOT imputed (used by the model
                                   pipeline so imputation is fitted on training data only)
    data/processed/clean.csv       fully cleaned (imputed + extreme outliers capped); used for EDA and MySQL
    reports/cleaning_summary.json  counts for every step (used in the report and the live explanation)
"""
import argparse
import json

import numpy as np
import pandas as pd

from src.config import (
    BINARY,
    CATEGORICAL,
    CLEAN_CSV,
    DATA_PROCESSED,
    DATA_RAW,
    ID_COL,
    NUMERIC,
    REPORTS_DIR,
    TARGET,
)

RAW_FILE = DATA_RAW / "fintech_savings_dormancy.csv"
VALIDATED_CSV = DATA_PROCESSED / "validated.csv"
SUMMARY_JSON = REPORTS_DIR / "cleaning_summary.json"

AGE_VALID = (18, 100)        # ages 0, 110 and 125 appear in the raw data
DAYS_MAX_VALID = 365         # 999 is a placeholder value (9 rows)
UNKNOWN = "Unknown"          # label for missing categorical values
MONEY_COLS = ["annual_income_inr", "monthly_spend_inr", "average_balance_inr"]
IQR_K = 1.5                  # used to detect and report outliers
CAP_K = 3.0                  # money columns are capped at Q1/Q3 -/+ 3 x IQR (extreme outliers only)
COUNT_COLS = [
    "age",
    "account_tenure_months",
    "monthly_transactions",
    "failed_payments_6m",
    "support_tickets_6m",
    "days_since_last_login",
]


def load_raw(path=RAW_FILE):
    """Read the raw course CSV into a DataFrame."""
    return pd.read_csv(path)


def iqr_bounds(series, k=IQR_K):
    """Return (lower, upper) fences: Q1 - k*IQR and Q3 + k*IQR, ignoring missing values."""
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    return float(q1 - k * iqr), float(q3 + k * iqr)


def remove_duplicates(df):
    """Drop fully duplicated rows, then repeated customer_id values (keep the first)."""
    before = len(df)
    df = df.drop_duplicates()
    dup_rows = before - len(df)
    df = df.drop_duplicates(subset=ID_COL, keep="first")
    dup_ids = before - dup_rows - len(df)
    return df.reset_index(drop=True), {"duplicate_rows": int(dup_rows), "duplicate_customer_ids": int(dup_ids)}


def standardize_categoricals(df):
    """Trim spaces and turn blank strings into missing."""
    df = df.copy()
    for col in CATEGORICAL:
        s = df[col].astype("object").where(df[col].notna(), None)
        s = s.map(lambda v: v.strip() if isinstance(v, str) else v)
        df[col] = s.replace("", np.nan)
    return df


def flag_invalid(df):
    """Set impossible values to missing. Returns (df, counts per rule)."""
    df = df.copy()
    counts = {}

    bad = (df["age"] < AGE_VALID[0]) | (df["age"] > AGE_VALID[1])
    counts[f"age outside {AGE_VALID[0]}-{AGE_VALID[1]}"] = int(bad.sum())
    df.loc[bad, "age"] = np.nan

    bad = df["days_since_last_login"] > DAYS_MAX_VALID
    counts[f"days_since_last_login > {DAYS_MAX_VALID}"] = int(bad.sum())
    df.loc[bad, "days_since_last_login"] = np.nan

    for col in NUMERIC:
        bad = df[col] < 0
        if bad.any():
            counts[f"{col} < 0"] = int(bad.sum())
            df.loc[bad, col] = np.nan

    for col in BINARY:
        bad = df[col].notna() & ~df[col].isin([0, 1])
        if bad.any():
            counts[f"{col} not 0/1"] = int(bad.sum())
            df.loc[bad, col] = np.nan
    return df, counts


def outlier_report(df, cols=NUMERIC, k=IQR_K):
    """Number of IQR outliers (k x IQR rule) per numeric column, on non-missing values."""
    report = {}
    for col in cols:
        lo, hi = iqr_bounds(df[col], k)
        n = int(((df[col] < lo) | (df[col] > hi)).sum())
        report[col] = {"lower_fence": round(lo, 2), "upper_fence": round(hi, 2), "outliers": n}
    return report


def impute(df):
    """Median for numeric/binary columns, 'Unknown' for categorical. Returns (df, values used)."""
    df = df.copy()
    used = {}
    for col in NUMERIC + BINARY:
        if df[col].isna().any():
            med = float(df[col].median())
            if col in COUNT_COLS or col in BINARY:
                med = float(round(med))
            df[col] = df[col].fillna(med)
            used[col] = med
    for col in CATEGORICAL:
        if df[col].isna().any():
            df[col] = df[col].fillna(UNKNOWN)
            used[col] = UNKNOWN
    return df, used


def cap_outliers(df, bounds):
    """Clip the money columns to the pre-computed (lower, upper) bounds. Returns (df, rows capped)."""
    df = df.copy()
    capped = {}
    for col, (lo, hi) in bounds.items():
        n = int(((df[col] < lo) | (df[col] > hi)).sum())
        df[col] = df[col].clip(lower=lo, upper=hi)
        capped[col] = {"lower": round(lo, 2), "upper": round(hi, 2), "rows_capped": n}
    return df, capped


def to_final_dtypes(df):
    """Whole-number columns become int64 once nothing is missing."""
    df = df.copy()
    for col in COUNT_COLS + BINARY + [TARGET]:
        df[col] = df[col].astype("int64")
    for col in CATEGORICAL:
        df[col] = df[col].astype("object")
    return df


def clean(raw):
    """Full cleaning. Returns (validated, clean, summary)."""
    summary = {"rows_in": int(len(raw)), "columns": int(raw.shape[1])}
    summary["missing_before"] = {c: int(n) for c, n in raw.isna().sum().items() if n}

    df, summary["duplicates"] = remove_duplicates(raw)

    missing_target = int(df[TARGET].isna().sum())
    summary["rows_dropped_missing_target"] = missing_target
    df = df.dropna(subset=[TARGET])

    df = standardize_categoricals(df)
    validated, summary["invalid_values_set_to_missing"] = flag_invalid(df)
    summary["missing_after_validation"] = {c: int(n) for c, n in validated.isna().sum().items() if n}
    summary["outliers_iqr_1.5"] = outlier_report(validated)

    # money cannot be negative, so the lower cap is floored at 0
    cap_bounds = {c: (max(iqr_bounds(validated[c], CAP_K)[0], 0.0), iqr_bounds(validated[c], CAP_K)[1]) for c in MONEY_COLS}
    cleaned, summary["imputed_with"] = impute(validated)
    cleaned, summary["capped_extreme_outliers_iqr_3"] = cap_outliers(cleaned, cap_bounds)
    cleaned = to_final_dtypes(cleaned)

    summary["rows_out"] = int(len(cleaned))
    summary["missing_after_cleaning"] = int(cleaned.isna().sum().sum())
    summary["churn_rate"] = round(float(cleaned[TARGET].mean()), 4)
    summary["churn_counts"] = {str(k): int(v) for k, v in cleaned[TARGET].value_counts().sort_index().items()}
    return validated, cleaned, summary


def main():
    """Run all cleaning steps and save validated.csv, clean.csv and cleaning_summary.json."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--file", default=str(RAW_FILE), help="path to the raw CSV")
    args = parser.parse_args()

    validated, cleaned, summary = clean(load_raw(args.file))

    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    validated.to_csv(VALIDATED_CSV, index=False)
    cleaned.to_csv(CLEAN_CSV, index=False)
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2))

    print(f"rows in {summary['rows_in']} -> out {summary['rows_out']} | missing after cleaning: {summary['missing_after_cleaning']}")
    print(f"churn rate {summary['churn_rate']} {summary['churn_counts']}")
    print(f"wrote {VALIDATED_CSV.name}, {CLEAN_CSV.name}, {SUMMARY_JSON.name}")


if __name__ == "__main__":
    main()
