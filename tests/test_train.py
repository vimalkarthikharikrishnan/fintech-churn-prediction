import joblib
import pandas as pd
import pytest
from test_features import make_df

from src import train
from src.features import split_data


@pytest.fixture(scope="module")
def data():
    X_tr, _, y_tr, _ = split_data(make_df(n=1500, seed=3))
    return X_tr, y_tr


def test_three_models_with_class_weights():
    models = train.get_models(n_estimators=10)
    assert list(models) == ["Logistic Regression", "Random Forest", "Extra Trees"]
    for m in models.values():
        assert "balanced" in m.named_steps["clf"].class_weight


def test_score_models_returns_all_metrics(data):
    X, y = data
    out = train.score_models(train.get_models(n_estimators=10), X, y, train.make_cv(3))
    assert set(train.SCORING) <= set(out.columns)
    assert ((out["roc_auc"] >= 0) & (out["roc_auc"] <= 1)).all()


def test_tune_models_returns_best_params(data):
    X, y = data
    grids = {name: {"clf__min_samples_leaf": [20, 50]} if name != "Logistic Regression" else {"clf__C": [0.1, 1.0]}
             for name in train.PARAM_GRIDS}
    searches = train.tune_models(train.get_models(n_estimators=10), X, y, train.make_cv(3), grids=grids)
    assert set(searches) == set(train.PARAM_GRIDS)
    assert all(hasattr(s, "best_params_") for s in searches.values())


def test_pick_winner_prefers_simpler_model_inside_margin():
    scores = pd.DataFrame(
        {"average_precision": [0.170, 0.172, 0.160], "average_precision_std": [0.01, 0.01, 0.01]},
        index=["Logistic Regression", "Random Forest", "Extra Trees"],
    )
    assert train.pick_winner(scores) == "Logistic Regression"
    scores.loc["Random Forest", "average_precision"] = 0.19
    assert train.pick_winner(scores) == "Random Forest"


def test_save_model_roundtrip_and_size_guard(tmp_path, data):
    X, y = data
    model = train.get_models(n_estimators=10)["Logistic Regression"].fit(X, y)
    path = tmp_path / "m.joblib"
    assert train.save_model(model, path) < 1
    assert 0 <= joblib.load(path).predict_proba(X.head(3))[:, 1].max() <= 1
    with pytest.raises(ValueError, match="limit"):
        train.save_model(model, tmp_path / "big.joblib", max_mb=0)
    assert not (tmp_path / "big.joblib").exists()
