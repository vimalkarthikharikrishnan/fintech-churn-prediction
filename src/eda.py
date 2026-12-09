"""Phase 2 - reusable EDA plotting helpers. Every function saves a PNG in reports/figures/ and returns the figure."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import BINARY, CATEGORICAL, FIGURES_DIR, NUMERIC, TARGET

STAYED, CHURNED = "#4C78A8", "#E45756"
MONEY = ["annual_income_inr", "monthly_spend_inr", "average_balance_inr"]


def _style():
    sns.set_theme(style="whitegrid", context="notebook")


def save_fig(fig, name):
    """Save a chart into reports/figures."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / name, dpi=150)
    return fig


def churn_rate_table(df, col, bins=None, labels=None):
    """Customers, churners and churn rate for each value (or bin) of a column."""
    key = pd.cut(df[col], bins=bins, labels=labels, include_lowest=True) if bins is not None else df[col]
    t = df.groupby(key, observed=True)[TARGET].agg(customers="size", churned="sum", churn_rate="mean")
    t["churn_rate"] = t["churn_rate"].round(4)
    return t


# ---------- univariate ----------
def plot_numeric_distributions(df, name="02_univariate_numeric.png"):
    """Histograms of each numeric column (univariate)."""
    _style()
    cols = NUMERIC
    fig, axes = plt.subplots(3, 3, figsize=(12, 9))
    for ax, col in zip(axes.ravel(), cols):
        x = df[col]
        if bool((x % 1 == 0).all()):
            # whole-number column: exact bin edges half a unit below each integer, so every bar holds the same
            # number of whole values (seaborn's own binning stretched the bins and put 3 values in one bar)
            width = 1 if x.nunique() <= 30 else max(1, int(np.ceil((x.max() - x.min()) / 40)))
            edges = np.arange(x.min() - 0.5, x.max() + width + 0.5, width)
            counts, _ = np.histogram(x, bins=edges)
            ax.bar(edges[:-1], counts, width=width, align="edge", color=STAYED, edgecolor="white")
        else:
            sns.histplot(x, bins=40, ax=ax, color=STAYED, edgecolor="white")
        ax.axvline(df[col].median(), color=CHURNED, ls="--", lw=1.2)
        ax.set_title(f"{col}\nmedian {df[col].median():,.0f}", fontsize=10)
        ax.set_xlabel("")
    fig.suptitle("Numeric features (red dashed line = median)", y=1.0)
    return save_fig(fig, name)


def plot_categorical_counts(df, name="02_univariate_categorical.png"):
    """Bar charts of each category column (univariate)."""
    _style()
    cols = CATEGORICAL + BINARY
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5))
    for ax, col in zip(axes.ravel(), cols):
        order = df[col].value_counts().index
        sns.countplot(x=df[col].astype(str), order=order.astype(str), ax=ax, color=STAYED)
        ax.set_title(col, fontsize=10)
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=20)
    fig.suptitle("Categorical and yes/no features", y=1.0)
    return save_fig(fig, name)


# ---------- bivariate ----------
def plot_churn_rate_by_category(df, name="02_bivariate_churn_by_category.png"):
    """Churn rate for each value of each category column (bivariate)."""
    _style()
    cols = CATEGORICAL + BINARY
    overall = df[TARGET].mean()
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), sharey=True)
    for ax, col in zip(axes.ravel(), cols):
        t = churn_rate_table(df, col)
        sns.barplot(x=t.index.astype(str), y=t["churn_rate"] * 100, ax=ax, color=STAYED)
        ax.axhline(overall * 100, color=CHURNED, ls="--", lw=1.2)
        ax.set_title(col, fontsize=10)
        ax.set_xlabel("")
        ax.set_ylabel("churn rate (%)")
        ax.tick_params(axis="x", rotation=30)
        plt.setp(ax.get_xticklabels(), ha="right")
    fig.suptitle(f"Churn rate by category (red dashed = overall {overall:.1%})", y=1.0)
    return save_fig(fig, name)


def plot_numeric_by_churn(df, name="02_bivariate_numeric_by_churn.png"):
    """Compare each numeric column for churned and retained customers (bivariate)."""
    _style()
    fig, axes = plt.subplots(3, 3, figsize=(12, 10))
    for ax, col in zip(axes.ravel(), NUMERIC):
        sns.boxplot(data=df, x=TARGET, y=col, ax=ax, palette=[STAYED, CHURNED], hue=TARGET, legend=False, fliersize=1)
        if col in MONEY:
            ax.set_yscale("log")
        ax.set_xticks([0, 1], ["stayed", "churned"])
        ax.set_xlabel("")
        ax.set_title(col + (" (log scale)" if col in MONEY else ""), fontsize=10)
    fig.suptitle("Numeric features: churned vs stayed", y=1.0)
    return save_fig(fig, name)


def plot_binned_churn_rate(df, col, bins, labels, name, title=None):
    """Bar chart of churn rate over bins of a numeric column, annotated with the customer count."""
    _style()
    t = churn_rate_table(df, col, bins=bins, labels=labels)
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.barplot(x=t.index.astype(str), y=t["churn_rate"] * 100, ax=ax, color=STAYED)
    ax.axhline(df[TARGET].mean() * 100, color=CHURNED, ls="--", lw=1.2)
    for i, (rate, n) in enumerate(zip(t["churn_rate"], t["customers"])):
        ax.text(i, rate * 100 + 0.15, f"{rate:.1%}\nn={n:,}", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("churn rate (%)")
    ax.set_xlabel(col)
    ax.set_ylim(0, t["churn_rate"].max() * 100 * 1.3)
    ax.set_title(title or f"Churn rate by {col}")
    save_fig(fig, name)
    return fig, t


# ---------- multivariate ----------
def plot_correlation(df, name="02_multivariate_correlation.png"):
    """Correlation heatmap of the numeric columns and churn (multivariate)."""
    _style()
    cols = NUMERIC + BINARY + [TARGET]
    corr = df[cols].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(9, 7.5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=ax, annot_kws={"size": 7}, cbar_kws={"shrink": 0.8})
    ax.set_title("Spearman correlation (numeric, yes/no and target)")
    save_fig(fig, name)
    return fig, corr


def plot_churn_heatmap(df, row, col, name, row_bins=None, row_labels=None, min_n=50):
    """Churn rate (%) for every combination of two columns. Cells with fewer than min_n customers are hidden
    (a rate based on a handful of customers is not reliable)."""
    _style()
    r = pd.cut(df[row], bins=row_bins, labels=row_labels, include_lowest=True) if row_bins is not None else df[row]
    pivot = df.pivot_table(index=r, columns=col, values=TARGET, aggfunc="mean", observed=True) * 100
    counts = df.pivot_table(index=r, columns=col, values=TARGET, aggfunc="size", observed=True)
    small = counts < min_n
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.heatmap(pivot, mask=small, annot=True, fmt=".1f", cmap="Reds", ax=ax, cbar_kws={"label": "churn rate (%)"})
    for i in range(small.shape[0]):
        for j in range(small.shape[1]):
            if small.iloc[i, j]:
                ax.text(j + 0.5, i + 0.5, f"n<{min_n}", ha="center", va="center", fontsize=8, color="#777777")
    ax.set_title(f"Churn rate (%) by {row} x {col}")
    save_fig(fig, name)
    return fig, pivot, counts


def plot_effect_sizes(results, name="02_stat_tests_effect_sizes.png"):
    """Distance of each feature from 'no relation' (Cramer's V, or |AUC - 0.5|), coloured by significance."""
    _style()
    r = results.sort_values("distance_from_null")
    colors = [CHURNED if s else "#9E9E9E" for s in r["significant"]]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(r["feature"], r["distance_from_null"], color=colors)
    ax.set_xlabel("effect size (Cramer's V for categories, |AUC - 0.5| for numbers)")
    ax.set_title("Strength of each feature's link to churn\n(red = significant after Bonferroni, grey = not)")
    return save_fig(fig, name)
