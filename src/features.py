"""Phase 3 - features, train/test split and the preprocessing pipeline.

Design (the reasons are written in notebooks/03_features_and_split.ipynb):
  * The model input is data/processed/validated.csv (invalid values already set to missing, NOT imputed).
  * The data is split 80:20 (stratified on churn_90d) BEFORE anything is learned from it.
  * Capping, imputation, scaling and one-hot encoding live in one scikit-learn pipeline, so every number they
    learn (median, IQR fence, mean, std, category list) comes from the training rows only.
  * Class imbalance is handled with class weights inside the models (Phase 4), not by resampling.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    BINARY,
    CATEGORICAL,
    DATA_PROCESSED,
    ID_COL,
    NUMERIC,
    RANDOM_STATE,
    TARGET,
    TEST_SIZE,
)

VALIDATED_CSV = DATA_PROCESSED / "validated.csv"
UNKNOWN = "Unknown"
MONEY_COLS = ["annual_income_inr", "monthly_spend_inr", "average_balance_inr"]
# Columns whose extreme values are capped at Q1/Q3 -/+ 3 x IQR inside the pipeline (same rule as Phase 1 for money).
# days_since_last_login is added because a few customers sit at 180, 240 or 365 days (a placeholder-like pattern, `unconfirmed`)
# and a linear model would extrapolate them to a score of about 1.0, although only 1 of 34 such training customers churned.
CAPPED_COLS = MONEY_COLS + ["days_since_last_login"]
CAP_K = 3.0

FEATURES = NUMERIC + BINARY + CATEGORICAL  # the 15 model inputs (id and target are excluded)


def load_validated(path=VALIDATED_CSV):
    """Read the validated (not imputed) data. Run `python -m src.data_cleaning` first if it is missing."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python -m src.data_cleaning` first.")
    return pd.read_csv(path)


def split_data(df, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    """Stratified 80:20 split. Returns X_train, X_test, y_train, y_test (id column dropped from X)."""
    X = df[FEATURES]
    y = df[TARGET].astype(int)
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)


class IQRCapper(BaseEstimator, TransformerMixin):
    """Clip columns to [Q1 - k*IQR, Q3 + k*IQR] with the fences learned on the training data.

    The lower fence is floored at 0 because the capped columns (money amounts and day counts) cannot be negative.
    Missing values are left alone (the imputer after this step fills them).
    """

    def __init__(self, columns=None, k=CAP_K):
        self.columns = columns
        self.k = k

    def fit(self, X, y=None):
        """Learn the lower and upper limit of each column from the training rows only."""
        X = pd.DataFrame(X)
        self.columns_ = list(self.columns) if self.columns is not None else list(X.columns)
        self.bounds_ = {}
        for col in self.columns_:
            q1, q3 = X[col].quantile(0.25), X[col].quantile(0.75)
            iqr = q3 - q1
            self.bounds_[col] = (max(float(q1 - self.k * iqr), 0.0), float(q3 + self.k * iqr))
        return self

    def get_feature_names_out(self, input_features=None):
        """Return the column names (needed by scikit-learn pipelines)."""
        return np.asarray(input_features if input_features is not None else self.columns_, dtype=object)

    def transform(self, X):
        """Clip values outside the learned limits; rows are never dropped."""
        X = pd.DataFrame(X).copy()
        for col, (lo, hi) in self.bounds_.items():
            X[col] = X[col].clip(lower=lo, upper=hi)
        return X


def build_preprocessor():
    """ColumnTransformer: cap (money and login-gap columns) + median-impute + scale numerics, impute + one-hot categoricals."""
    capped = [c for c in NUMERIC if c in CAPPED_COLS]
    numeric = Pipeline(
        [
            ("cap", IQRCapper(columns=capped)),
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    binary = SimpleImputer(strategy="most_frequent")  # already 0/1, so no scaling is needed
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="constant", fill_value=UNKNOWN)),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [("num", numeric, NUMERIC), ("bin", binary, BINARY), ("cat", categorical, CATEGORICAL)],
        verbose_feature_names_out=False,
    )


def imbalance_summary(y):
    """Counts, churn rate and the imbalance ratio (non-churn per churn customer)."""
    y = pd.Series(y)
    counts = y.value_counts().sort_index()
    return {
        "rows": int(len(y)),
        "not_churned": int(counts.get(0, 0)),
        "churned": int(counts.get(1, 0)),
        "churn_rate": round(float(y.mean()), 4),
        "imbalance_ratio": round(float(counts.get(0, 0) / max(counts.get(1, 0), 1)), 1),
        "majority_class_accuracy": round(float(1 - y.mean()), 4),
    }


def compare_class_weights(X_train, y_train, cv_splits=5):
    """Logistic Regression with and without class weights, scored on out-of-fold training predictions at 0.5.

    Only the training rows are used. Returns one row per setting with the metrics and how many customers were flagged.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    cv = StratifiedKFold(cv_splits, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for name, weight in [("no class weights", None), ("class_weight='balanced'", "balanced")]:
        model = Pipeline(
            [("prep", build_preprocessor()), ("clf", LogisticRegression(max_iter=1000, class_weight=weight))]
        )
        proba = cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
        pred = (proba >= 0.5).astype(int)
        rows.append(
            {
                "setting": name,
                "accuracy": (pred == y_train).mean(),
                "precision": precision_score(y_train, pred, zero_division=0),
                "recall": recall_score(y_train, pred),
                "f1": f1_score(y_train, pred),
                "roc_auc": roc_auc_score(y_train, proba),
                "pr_auc": average_precision_score(y_train, proba),
                "customers_flagged": int(pred.sum()),
            }
        )
    return pd.DataFrame(rows).set_index("setting").round(3)
