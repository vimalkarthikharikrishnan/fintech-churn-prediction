import numpy as np
import pandas as pd
import pytest
from test_features import make_df

from src import evaluate, train
from src.features import split_data


def toy():
    y = np.array([0, 0, 0, 0, 0, 0, 1, 1, 0, 1])
    p = np.array([0.1, 0.2, 0.15, 0.3, 0.05, 0.6, 0.7, 0.8, 0.2, 0.4])
    return y, p


def test_metrics_at_matches_hand_count():
    y, p = toy()
    m = evaluate.metrics_at(y, p, 0.5)
    # flagged: 0.6 (neg), 0.7 (pos), 0.8 (pos) -> tp=2 fp=1 fn=1 tn=6
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 1, 1, 6)
    assert m["precision"] == pytest.approx(2 / 3) and m["recall"] == pytest.approx(2 / 3)
    assert m["f1"] == pytest.approx(2 / 3) and m["accuracy"] == pytest.approx(0.8)
    assert m["flagged_share"] == pytest.approx(0.3)


def test_f1_at_agrees_with_metrics_at():
    y, p = toy()
    for thr in [0.1, 0.35, 0.5, 0.75]:
        assert evaluate.f1_at(y, p, thr) == pytest.approx(evaluate.metrics_at(y, p, thr)["f1"])


def test_best_threshold_has_highest_f1_in_sweep():
    y, p = toy()
    thr, sweep = evaluate.best_threshold(y, p)
    assert sweep["f1"].max() == pytest.approx(evaluate.metrics_at(y, p, thr)["f1"])


def test_cost_thresholds_get_lower_as_misses_cost_more():
    rng = np.random.default_rng(0)
    y = (rng.random(4000) < 0.05).astype(int)
    p = np.clip(0.05 + 0.3 * y + rng.normal(0, 0.15, 4000), 0, 1)
    out = evaluate.cost_optimal_thresholds(y, p, ratios=[1, 10, 50])
    assert out["threshold"].is_monotonic_decreasing
    assert out["recall"].is_monotonic_increasing


def test_bootstrap_interval_contains_point_estimate():
    y, p = toy()
    y = np.tile(y, 30)
    p = np.tile(p, 30) + np.random.default_rng(1).normal(0, 0.02, 300)
    ci = evaluate.bootstrap_ci(y, p, 0.5, n_boot=200)
    point = evaluate.metrics_at(y, p, 0.5)
    for k, (lo, hi) in ci.items():
        assert lo <= point[k] <= hi


def test_paired_bootstrap_same_model_is_zero():
    y, p = toy()
    mean, ci = evaluate.paired_bootstrap_diff(np.tile(y, 20), np.tile(p, 20), 0.5, np.tile(p, 20), 0.5, n_boot=100)
    assert mean == 0 and ci == [0.0, 0.0]


def test_calibration_table_groups_are_equal_and_ordered():
    y, p = toy()
    t = evaluate.calibration_table(np.tile(y, 10), np.tile(p, 10) + np.arange(100) * 1e-6, bins=5)
    assert (t["customers"] == 20).all() and t["avg_score"].is_monotonic_increasing


def test_importance_tables_cover_every_column():
    X_tr, _, y_tr, _ = split_data(make_df(n=2000, seed=5))
    model = train.get_models()["Logistic Regression"].fit(X_tr, y_tr)
    coefs = evaluate.coefficient_table(model)
    perm = evaluate.permutation_table(model, X_tr, y_tr, n_repeats=2)
    assert len(coefs) == len(model.named_steps["prep"].get_feature_names_out())
    assert set(perm["feature"]) == set(X_tr.columns)
    assert coefs["coefficient"].abs().is_monotonic_decreasing


def test_get_tuned_models_applies_settings():
    models = train.get_tuned_models({"Random Forest": {"max_depth": 5, "min_samples_leaf": 7}})
    clf = models["Random Forest"].named_steps["clf"]
    assert clf.max_depth == 5 and clf.min_samples_leaf == 7


def test_threshold_table_matches_metrics_at():
    y, p = toy()
    table = evaluate.threshold_table(y, p, start=0.3, stop=0.7, step=0.1)
    assert list(table["threshold"]) == [0.3, 0.4, 0.5, 0.6, 0.7]
    row = table.set_index("threshold").loc[0.5]
    m = evaluate.metrics_at(y, p, 0.5)
    assert row["precision"] == pytest.approx(round(m["precision"], 4)) and row["recall"] == pytest.approx(round(m["recall"], 4))
    assert row["flagged_share"] == pytest.approx(0.3)
    assert table["flagged_share"].is_monotonic_decreasing  # a higher threshold never flags more customers
