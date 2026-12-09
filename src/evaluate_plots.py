"""Phase 5 - figures for the evaluation notebook (saved to reports/figures/ with eda.save_fig)."""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve

from src.eda import save_fig

BLUE, GREY, RED, GREEN = "#1f6feb", "#9aa5b1", "#d1242f", "#2da44e"


def _clean(ax):
    ax.spines[["top", "right"]].set_visible(False)


def plot_threshold_selection(sweep, chosen, default=0.5, name="05_threshold_selection.png"):
    """Precision, recall and F1 against the threshold (training folds)."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(sweep["threshold"], sweep["recall"], color=GREEN, label="Recall")
    ax.plot(sweep["threshold"], sweep["precision"], color=BLUE, label="Precision")
    ax.plot(sweep["threshold"], sweep["f1"], color="black", lw=2, label="F1")
    ax.axvline(chosen, color=RED, ls="--", lw=1)
    ax.text(chosen + 0.01, 0.9, f"chosen {chosen:.2f}\n(highest F1)", color=RED, fontsize=9, va="top")
    ax.axvline(default, color=GREY, ls=":", lw=1.5)
    ax.text(default - 0.01, 0.9, "default 0.50", color="#57606a", fontsize=9, ha="right", va="top")
    ax.set_xlim(0.2, 1.0); ax.set_ylim(0, 1)
    ax.set_xlabel("decision threshold (flag customer if score is at least this)")
    ax.set_title("Choosing the threshold on out-of-fold training predictions")
    ax.legend(frameon=False, loc="center left"); _clean(ax)
    return save_fig(fig, name)


def plot_roc_pr(y_true, proba, base_rate, name="05_roc_pr_curves.png"):
    """ROC and precision-recall curves on the test rows."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    fpr, tpr, _ = roc_curve(y_true, proba)
    axes[0].plot(fpr, tpr, color=BLUE, lw=2); axes[0].plot([0, 1], [0, 1], color=GREY, ls="--")
    axes[0].set(xlabel="false positive rate", ylabel="recall (true positive rate)", title="ROC curve (test rows)")
    prec, rec, _ = precision_recall_curve(y_true, proba)
    axes[1].plot(rec[:-1], prec[:-1], color=BLUE, lw=2)  # the last point (recall 0, precision 1) is only a plotting convention
    axes[1].axhline(base_rate, color=GREY, ls="--"); axes[1].text(0.5, base_rate - 0.01, f"no skill = {base_rate:.2f}", ha="center", va="top", fontsize=9, color="#57606a")
    axes[1].set(xlabel="recall", ylabel="precision", title="Precision-recall curve (test rows)", xlim=(0, 1), ylim=(0, 1))
    for a in axes: _clean(a)
    return save_fig(fig, name)


def plot_confusion_matrices(cases, name="05_confusion_matrix.png"):
    """`cases` is a list of (title, metrics dict with tp/fp/fn/tn). Cells show counts and the share of each actual class."""
    fig, axes = plt.subplots(1, len(cases), figsize=(5.2 * len(cases), 4.4))
    axes = np.atleast_1d(axes)
    for ax, (title, m) in zip(axes, cases):
        grid = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        share = grid / grid.sum(axis=1, keepdims=True)
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{grid[i, j]:,}\n({share[i, j]:.0%} of row)", ha="center", va="center",
                        color="white" if share[i, j] > 0.5 else "black", fontsize=10)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["predicted stay", "predicted churn"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["actually stayed", "actually churned"])
        ax.set_title(title, fontsize=10)
    return save_fig(fig, name)


def plot_feature_importance(coefs, perm, top=10, name="05_feature_importance.png"):
    """Left: Logistic Regression odds ratios (top coefficients). Right: PR-AUC lost when a column is shuffled."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    c = coefs.head(top).iloc[::-1]
    axes[0].barh(c["feature"], c["odds_ratio"] - 1, left=1, color=[RED if v > 1 else BLUE for v in c["odds_ratio"]])
    axes[0].axvline(1, color="black", lw=1)
    axes[0].set(title=f"Top {top} coefficients: odds ratio\n(red raises churn risk, blue lowers it)", xlabel="odds ratio (1 = no effect)")
    p = perm.head(top).iloc[::-1]
    axes[1].barh(p["feature"], p["pr_auc_drop"], xerr=p["pr_auc_drop_std"], color=BLUE, capsize=2)
    axes[1].set(title="Permutation importance (test rows)\nPR-AUC lost when the column is shuffled", xlabel="drop in PR-AUC")
    for a in axes: _clean(a)
    return save_fig(fig, name)


def plot_score_groups(table, name="05_score_groups.png"):
    """Actual churn rate in ten equal groups of customers ranked by score (group 10 = highest scores)."""
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(table.index.astype(int), table["actual_churn_rate"], color=BLUE)
    avg = table["actual_churn_rate"].mul(table["customers"]).sum() / table["customers"].sum()
    ax.axhline(avg, color=RED, ls="--", lw=1); ax.text(0.6, avg + 0.004, f"overall churn rate {avg:.1%}", color=RED, fontsize=9)
    for g, v in zip(table.index.astype(int), table["actual_churn_rate"]):
        ax.text(g, v + 0.003, f"{v:.1%}", ha="center", fontsize=8)
    ax.set_xticks(table.index.astype(int))
    ax.set(xlabel="score group (1 = lowest scores, 10 = highest)", ylabel="actual churn rate", title="Churn rate by score group (test rows)")
    _clean(ax)
    return save_fig(fig, name)
