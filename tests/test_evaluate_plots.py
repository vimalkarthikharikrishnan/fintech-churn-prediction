import numpy as np
import pandas as pd
import pytest

from src import eda, evaluate, evaluate_plots


@pytest.fixture(autouse=True)
def tmp_figs(tmp_path, monkeypatch):
    monkeypatch.setattr(eda, "FIGURES_DIR", tmp_path)
    return tmp_path


def test_all_plots_write_files(tmp_figs):
    rng = np.random.default_rng(0)
    y = (rng.random(3000) < 0.05).astype(int)
    p = np.clip(0.3 + 0.3 * y + rng.normal(0, 0.15, 3000), 0, 1)
    thr, sweep = evaluate.best_threshold(y, p)
    m = evaluate.metrics_at(y, p, thr)
    evaluate_plots.plot_threshold_selection(sweep, thr)
    evaluate_plots.plot_roc_pr(y, p, y.mean())
    evaluate_plots.plot_confusion_matrices([("a", m), ("b", evaluate.metrics_at(y, p, 0.5))])
    coefs = pd.DataFrame({"feature": list("abcdef"), "coefficient": np.arange(6), "odds_ratio": np.exp(np.arange(6) * 0.1)})
    perm = pd.DataFrame({"feature": list("abcdef"), "pr_auc_drop": np.arange(6) / 100, "pr_auc_drop_std": 0.001})
    evaluate_plots.plot_feature_importance(coefs, perm, top=4)
    evaluate_plots.plot_score_groups(evaluate.calibration_table(y, p))
    assert len(list(tmp_figs.glob("05_*.png"))) == 5
