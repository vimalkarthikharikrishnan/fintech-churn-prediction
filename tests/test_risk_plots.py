import numpy as np

from src import eda, risk_plots


def test_bin_table_and_figure(tmp_path, monkeypatch):
    monkeypatch.setattr(eda, "FIGURES_DIR", tmp_path)
    rng = np.random.default_rng(0)
    s = rng.random(2000)
    y = (rng.random(2000) < s * 0.2).astype(int)
    table = risk_plots.churn_by_score_bin(s, y)
    assert table["customers"].sum() == 2000 and table["churn_rate"].between(0, 1).all()
    stats = {k: {b: {"observed_churn_rate": 0.1} for b in ["Low", "Medium", "High"]} for k in ["training", "test"]}
    risk_plots.plot_risk_bands(table, stats, {"medium": 0.5, "high": 0.73}, 0.05)
    assert (tmp_path / "06_risk_bands.png").exists()
