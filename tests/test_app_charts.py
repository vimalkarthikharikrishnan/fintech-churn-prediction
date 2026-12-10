"""The interactive charts and the files behind them."""
import pandas as pd
import pytest

from src import app_logic as al
from src import chart_data as cd
from src.app_charts import CHARTS, build_chart


@pytest.fixture(scope="module")
def results():
    return al.load_results()


def test_every_chart_builds_for_every_feature_option(results):
    for title, (caption, _, options) in CHARTS.items():
        assert caption
        for feature in options or [None]:
            panels = build_chart(title, results, feature)
            assert 1 <= len(panels) <= 2
            for panel in panels:
                panel.to_dict()  # compiles the Vega-Lite spec; raises if a field name or encoding is wrong


def test_there_are_fourteen_charts():
    assert len(CHARTS) == 14


def test_unknown_feature_falls_back_to_the_first_option(results):
    assert build_chart("Numeric features", results, "not_a_column")[0].to_dict()


def test_chart_data_files_exist_and_match_the_known_results():
    balance = pd.read_csv(cd.CHART_DATA_DIR / "class_balance.csv").set_index("outcome")
    assert balance.loc["Churned", "share"] == 0.05
    assert balance["customers"].sum() == 100_000
    groups = pd.read_csv(cd.CHART_DATA_DIR / "score_groups.csv")
    assert groups["group"].tolist() == list(range(1, 11))
    assert groups["churn_rate"].iloc[-1] > groups["churn_rate"].iloc[0]  # the highest-scored group churns most


def test_score_groups_and_roc_helpers_on_a_tiny_example():
    y = pd.Series([0, 0, 0, 0, 1, 0, 1, 1, 1, 1])
    scores = pd.Series([0.1, 0.2, 0.15, 0.3, 0.4, 0.35, 0.8, 0.7, 0.9, 0.6])
    groups = cd.score_groups(y, scores, groups=2)
    assert groups["churn_rate"].tolist() == [0.0, 1.0]
    roc, pr = cd.roc_and_pr(y, scores)
    assert roc["recall"].iloc[-1] == 1.0 and roc["false_positive_rate"].iloc[-1] == 1.0
    assert pr["precision"].between(0, 1).all()
