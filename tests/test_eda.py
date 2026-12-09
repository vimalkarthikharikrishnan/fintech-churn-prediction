import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd

from src import eda
from src.config import TARGET


def frame():
    return pd.DataFrame(
        {
            "grp": ["a"] * 100 + ["b"] * 100 + ["c"] * 10,
            "val": list(range(210)),
            TARGET: [1] * 10 + [0] * 90 + [1] * 40 + [0] * 60 + [1] * 5 + [0] * 5,
        }
    )


def test_churn_rate_table_counts_and_rates():
    t = eda.churn_rate_table(frame(), "grp")
    assert t.loc["a", "customers"] == 100 and abs(t.loc["a", "churn_rate"] - 0.10) < 1e-9
    assert t.loc["b", "churned"] == 40 and abs(t.loc["b", "churn_rate"] - 0.40) < 1e-9


def test_binned_churn_rate_saves_a_figure(tmp_path, monkeypatch):
    monkeypatch.setattr(eda, "FIGURES_DIR", tmp_path)
    fig, t = eda.plot_binned_churn_rate(frame(), "val", [-1, 100, 209], ["low", "high"], "x.png")
    assert (tmp_path / "x.png").exists() and list(t.index) == ["low", "high"]


def test_heatmap_hides_small_cells(tmp_path, monkeypatch):
    monkeypatch.setattr(eda, "FIGURES_DIR", tmp_path)
    df = frame()
    df["flag"] = np.where(np.arange(len(df)) % 2 == 0, "x", "y")
    fig, pivot, counts = eda.plot_churn_heatmap(df, "grp", "flag", "h.png", min_n=50)
    assert (tmp_path / "h.png").exists()
    assert (counts.loc["c"] < 50).all()          # group c has 10 customers -> hidden in the picture
    assert pivot.shape == counts.shape
