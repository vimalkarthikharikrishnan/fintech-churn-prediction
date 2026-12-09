"""Phase 6 - figure for the risk-scoring notebook."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.eda import save_fig
from src.predict import BAND_ORDER

BLUE, GREY, RED = "#1f6feb", "#9aa5b1", "#d1242f"
BAND_COLOURS = {"Low": "#2da44e", "Medium": "#d4a72c", "High": RED}
SCORE_EDGES = [0, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.8, 1.0]


def churn_by_score_bin(scores, y, edges=SCORE_EDGES, extra_edges=()):
    """Customers and observed churn rate in score bins. `extra_edges` (for example the band cut-offs) are added to the bin edges."""
    edges = sorted(set(edges) | set(extra_edges))
    d = pd.DataFrame({"score": np.asarray(scores), "y": np.asarray(y)})
    d["bin"] = pd.cut(d["score"], edges, include_lowest=True, precision=6)  # precision keeps the exact cut-off values
    out = d.groupby("bin", observed=True)["y"].agg(customers="size", churn_rate="mean")
    out["left"] = [max(iv.left, 0.0) for iv in out.index]
    out.index = [f"{max(iv.left, 0.0):.2f}-{iv.right:.2f}" for iv in out.index]
    return out


def plot_risk_bands(bin_table, band_stats, cutoffs, overall, name="06_risk_bands.png"):
    """Left: observed churn by score bin with the band cut-offs. Right: observed churn per band (training folds vs test)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    edges = bin_table["left"].tolist()
    colours = [BAND_COLOURS["High"] if e >= cutoffs["high"] - 1e-9 else BAND_COLOURS["Medium"] if e >= cutoffs["medium"] - 1e-9 else BAND_COLOURS["Low"] for e in edges]
    ax.bar(range(len(bin_table)), bin_table["churn_rate"], color=colours)
    for i, v in enumerate(bin_table["churn_rate"]):
        ax.text(i, v + 0.004, f"{v:.1%}", ha="center", fontsize=8)
    ax.axhline(overall, color=RED, ls="--", lw=1)
    ax.text(0, overall + 0.012, f"overall churn {overall:.1%}", color=RED, fontsize=9)
    ax.set_xticks(range(len(bin_table))); ax.set_xticklabels(bin_table.index, rotation=45, ha="right", fontsize=8)
    ax.set(xlabel="risk score range", ylabel="observed churn rate", title="Churn rate by risk score")
    ax = axes[1]
    x = np.arange(3); w = 0.38
    for off, key, label, colour in [(-w / 2, "training", "training folds", GREY), (w / 2, "test", "test rows", BLUE)]:
        vals = [band_stats[key][b]["observed_churn_rate"] for b in BAND_ORDER]
        ax.bar(x + off, vals, w, label=label, color=colour)
        for i, v in enumerate(vals):
            ax.text(i + off, v + 0.004, f"{v:.1%}", ha="center", fontsize=8)
    ax.axhline(overall, color=RED, ls="--", lw=1)
    ax.set_xticks(x); ax.set_xticklabels(BAND_ORDER)
    ax.set(title="Observed churn by risk band", ylabel="observed churn rate"); ax.legend(frameon=False)
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    return save_fig(fig, name)
