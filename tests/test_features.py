import numpy as np
import pandas as pd
import pytest

from src import features
from src.config import BINARY, CATEGORICAL, ID_COL, NUMERIC, TARGET


def make_df(n=1000, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            ID_COL: [f"C{i}" for i in range(n)],
            "age": rng.integers(18, 70, n).astype(float),
            "annual_income_inr": rng.normal(50000, 15000, n).clip(1000),
            "account_tenure_months": rng.integers(1, 72, n),
            "monthly_transactions": rng.integers(0, 30, n),
            "monthly_spend_inr": rng.normal(700, 200, n).clip(10),
            "average_balance_inr": rng.normal(7000, 2000, n).clip(10),
            "failed_payments_6m": rng.integers(0, 4, n).astype(float),
            "support_tickets_6m": rng.integers(0, 4, n),
            "days_since_last_login": rng.integers(0, 60, n).astype(float),
            "has_savings_goal": rng.integers(0, 2, n),
            "auto_save_enabled": rng.integers(0, 2, n),
            "region": rng.choice(["Metro", "Rural"], n),
            "employment_type": rng.choice(["Salaried", "Student"], n),
            "app_plan": rng.choice(["Basic", "Plus"], n),
            "risk_segment": rng.choice(["Low", "High"], n),
            TARGET: (rng.random(n) < 0.05).astype(int),
        }
    )
    df.loc[:20, "annual_income_inr"] = np.nan
    df.loc[:20, "employment_type"] = np.nan
    df.loc[5, "annual_income_inr"] = 10_000_000  # extreme outlier
    return df


def test_split_is_stratified_and_disjoint():
    df = make_df()
    X_tr, X_te, y_tr, y_te = features.split_data(df)
    assert len(X_tr) == 800 and len(X_te) == 200
    assert abs(y_tr.mean() - y_te.mean()) < 0.01
    assert set(X_tr.index).isdisjoint(X_te.index)
    assert ID_COL not in X_tr.columns and TARGET not in X_tr.columns
    assert list(X_tr.columns) == NUMERIC + BINARY + CATEGORICAL


def test_split_is_reproducible():
    df = make_df()
    a = features.split_data(df)[0].index
    b = features.split_data(df)[0].index
    assert list(a) == list(b)


def test_capper_learns_bounds_from_training_only():
    df = make_df()
    X_tr, X_te, _, _ = features.split_data(df)
    capper = features.IQRCapper(columns=["annual_income_inr"]).fit(X_tr)
    lo, hi = capper.bounds_["annual_income_inr"]
    assert lo >= 0
    out = capper.transform(X_te)
    assert out["annual_income_inr"].max() <= hi + 1e-9
    # the fences must not change when test rows change
    capper2 = features.IQRCapper(columns=["annual_income_inr"]).fit(X_tr)
    assert capper2.bounds_ == capper.bounds_


def test_preprocessor_output_has_no_missing_and_is_scaled():
    df = make_df()
    X_tr, X_te, _, _ = features.split_data(df)
    pre = features.build_preprocessor()
    A = pre.fit_transform(X_tr)
    B = pre.transform(X_te)
    assert not np.isnan(A).any() and not np.isnan(B).any()
    assert A.shape[1] == B.shape[1] == len(pre.get_feature_names_out())
    n_num = len(NUMERIC)
    assert np.allclose(A[:, :n_num].mean(axis=0), 0, atol=1e-6)
    assert np.allclose(A[:, :n_num].std(axis=0), 1, atol=1e-6)


def test_unseen_category_does_not_crash():
    df = make_df()
    X_tr, X_te, _, _ = features.split_data(df)
    pre = features.build_preprocessor().fit(X_tr)
    X_new = X_te.copy()
    X_new["region"] = "Mars"
    out = pre.transform(X_new)
    region_cols = [i for i, n in enumerate(pre.get_feature_names_out()) if n.startswith("region_")]
    assert out[:, region_cols].sum() == 0


def test_missing_category_becomes_unknown_column():
    df = make_df()
    X_tr, _, _, _ = features.split_data(df)
    pre = features.build_preprocessor().fit(X_tr)
    assert "employment_type_Unknown" in pre.get_feature_names_out()


def test_imbalance_summary():
    s = features.imbalance_summary(pd.Series([0] * 95 + [1] * 5))
    assert s["churned"] == 5 and s["imbalance_ratio"] == 19.0 and s["majority_class_accuracy"] == 0.95


def test_load_validated_missing_file_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="data_cleaning"):
        features.load_validated(tmp_path / "nope.csv")


def test_compare_class_weights_balanced_flags_more_customers():
    df = make_df(n=3000, seed=1)
    X_tr, _, y_tr, _ = features.split_data(df)
    out = features.compare_class_weights(X_tr, y_tr, cv_splits=3)
    assert list(out.index) == ["no class weights", "class_weight='balanced'"]
    assert out.loc["class_weight='balanced'", "customers_flagged"] >= out.loc["no class weights", "customers_flagged"]


def test_extreme_login_gap_is_capped_in_the_pipeline():
    df = make_df(n=1500, seed=11)
    df.loc[3, "days_since_last_login"] = 365.0
    X_tr, _, _, _ = features.split_data(df)
    pre = features.build_preprocessor().fit(X_tr)
    hi = pre.named_transformers_["num"].named_steps["cap"].bounds_["days_since_last_login"][1]
    assert hi < 365
    X_new = X_tr.head(2).copy()
    X_new["days_since_last_login"] = [365.0, hi]
    out = pre.transform(X_new)
    col = list(pre.get_feature_names_out()).index("days_since_last_login")
    assert out[0, col] == pytest.approx(out[1, col])  # 365 is treated like the upper fence
