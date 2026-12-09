import numpy as np
import pandas as pd
import pytest
from test_features import make_df

from src import predict, train
from src.config import ID_COL
from src.features import FEATURES, split_data

CUTS = {"medium": 0.5, "high": 0.7}


@pytest.fixture(scope="module")
def fitted():
    df = make_df(n=3000, seed=7)
    # give failed payments a real effect so the drivers are meaningful
    df["churn_90d"] = ((df["failed_payments_6m"].fillna(0) >= 3) & (np.random.default_rng(1).random(len(df)) < 0.5)).astype(int)
    X_tr, X_te, y_tr, y_te = split_data(df)
    model = train.get_models()["Logistic Regression"].fit(X_tr, y_tr)
    return df, X_tr, X_te, y_tr, model, predict.reference_means(model, X_tr)


def test_cutoffs_validation():
    assert predict.make_cutoffs(0.73) == {"medium": 0.5, "high": 0.73}
    with pytest.raises(ValueError):
        predict.make_cutoffs(0.4)


def test_assign_band_edges():
    out = predict.assign_band([0.0, 0.499, 0.5, 0.699, 0.7, 1.0], CUTS)
    assert list(out) == ["Low", "Low", "Medium", "Medium", "High", "High"]


def test_check_inputs_orders_columns_and_rejects_missing():
    df = make_df(n=50)
    out = predict.check_inputs(df.sample(frac=1, axis=1, random_state=0))
    assert list(out.columns) == FEATURES
    with pytest.raises(ValueError, match="Missing input columns"):
        predict.check_inputs(df.drop(columns=["age"]))


def test_score_frame_shapes_and_ranges(fitted):
    _, _, X_te, _, model, means = fitted
    out = predict.score_frame(model, X_te, CUTS, means)
    assert len(out) == len(X_te) and out.index.equals(X_te.index)
    assert out["churn_probability"].between(0, 1).all()
    assert set(out["risk_band"]) <= {"Low", "Medium", "High"}
    assert (out["flagged"] == (out["churn_probability"] >= CUTS["high"])).all()
    # band must agree with score order
    order = out.sort_values("churn_probability")["risk_band"].map({"Low": 0, "Medium": 1, "High": 2})
    assert order.is_monotonic_increasing


def test_contributions_sum_to_score_shift(fitted):
    """Summed contributions equal (log-odds of the customer) minus (log-odds of the average customer)."""
    _, X_tr, X_te, _, model, means = fitted
    contrib = predict.contributions(model, X_te.head(20), means)
    prep, clf = model.named_steps["prep"], model.named_steps["clf"]
    names = list(prep.get_feature_names_out())
    ref = np.array([means[n] for n in names])
    logit = prep.transform(X_te.head(20)) @ clf.coef_[0]
    assert np.allclose(contrib.sum(axis=1), logit - ref @ clf.coef_[0])


def test_top_drivers_name_failed_payments_for_risky_customer(fitted):
    _, X_tr, _, _, model, means = fitted
    risky = X_tr.iloc[[0]].copy()
    risky["failed_payments_6m"] = 3.0
    calm = risky.copy()
    calm["failed_payments_6m"] = 0.0
    assert "failed_payments_6m" in predict.top_drivers(model, risky, means).iloc[0]
    assert "failed_payments_6m" not in predict.top_drivers(model, calm, means).iloc[0]


def test_predict_one_accepts_missing_values(fitted):
    _, X_tr, _, _, model, means = fitted
    record = X_tr.iloc[0].to_dict()
    record["annual_income_inr"] = np.nan
    record["employment_type"] = None
    out = predict.predict_one(record, model, CUTS, means)
    assert 0 <= out["churn_probability"] <= 1 and out["risk_band"] in {"Low", "Medium", "High"}


def test_score_all_customers_covers_everyone_once(fitted):
    df, X_tr, X_te, y_tr, model, means = fitted
    table, scores = predict.score_all_customers(model, df, X_tr, X_te, y_tr, CUTS, means)
    assert len(table) == len(df) and table[ID_COL].is_unique
    assert table["split"].value_counts().to_dict() == {"train": len(X_tr), "test": len(X_te)}
    assert scores.notna().all()
    assert "churn_90d" not in table.columns  # labels and features are not exported


def test_band_summary_adds_up():
    y = np.array([0, 0, 1, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.6, 0.3, 0.8, 0.9])
    out = predict.band_summary(s, y, CUTS)
    assert out["customers"].sum() == 6 and out["share_of_all_churners"].sum() == pytest.approx(1.0)
    assert out.loc["High", "observed_churn_rate"] == 1.0 and out.loc["Low", "observed_churn_rate"] == 0.0
    assert out.loc["Medium", "customers"] == 1


def test_load_artifacts_missing_message(monkeypatch, tmp_path):
    monkeypatch.setattr(predict, "BANDS_JSON", tmp_path / "none.json")
    with pytest.raises(FileNotFoundError, match="src.predict"):
        predict.load_artifacts()
