"""Small data files behind the interactive charts in the Streamlit app.

The deployed app cannot see the raw or cleaned customer data (they are not in the public repo), so this script turns them
into a few small CSV files in reports/chart_data/. The app reads only those files and draws every chart itself.

Run once after the model is trained and scored:  python -m src.chart_data
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from src.config import BINARY, CATEGORICAL, CLEAN_CSV, ID_COL, NUMERIC, PREDICTIONS_DIR, REPORTS_DIR, TARGET
from src.predict import BANDS_JSON
from src.risk_plots import SCORE_EDGES, churn_by_score_bin

CHART_DATA_DIR = REPORTS_DIR / "chart_data"
RISK_CSV = PREDICTIONS_DIR / "customer_risk.csv"

# Bins for the "churn rate by ..." charts: column -> (bin edges, bin labels)
CHURN_BINS = {
    "account_tenure_months": ([0, 6, 12, 24, 36, 48, 72], ["1-6", "7-12", "13-24", "25-36", "37-48", "49-72"]),
    "failed_payments_6m": ([-0.5, 0.5, 1.5, 2.5, 10], ["0", "1", "2", "3+"]),
    "support_tickets_6m": ([-0.5, 0.5, 1.5, 2.5, 10], ["0", "1", "2", "3+"]),
    "days_since_last_login": ([-1, 7, 14, 30, 60, 365], ["0-7", "8-14", "15-30", "31-60", "61+"]),
    "age": ([17, 25, 35, 45, 55, 100], ["18-25", "26-35", "36-45", "46-55", "56+"]),
}


def class_balance(df):
    """Customers who stayed and who churned."""
    t = df[TARGET].map({0: "Stayed", 1: "Churned"}).value_counts().rename_axis("outcome").reset_index(name="customers")
    t["share"] = (t["customers"] / t["customers"].sum()).round(4)
    return t


def histograms(df, bins=40):
    """Counts per bin for every numeric column, split into stayed and churned customers."""
    rows = []
    for col in NUMERIC:
        x = df[col]
        if bool((x % 1 == 0).all()):  # whole numbers: one bin per value, or equal-width bins when there are many values
            width = 1 if x.nunique() <= 30 else max(1, int(np.ceil((x.max() - x.min()) / bins)))
            edges = np.arange(x.min() - 0.5, x.max() + width + 0.5, width)
        else:
            edges = np.linspace(x.min(), x.max(), bins + 1)
        for outcome, part in ((0, df[df[TARGET] == 0][col]), (1, df[df[TARGET] == 1][col])):
            counts, _ = np.histogram(part, bins=edges)
            for left, right, n in zip(edges[:-1], edges[1:], counts):
                rows.append({"feature": col, "bin_start": round(float(left), 2), "bin_end": round(float(right), 2),
                             "outcome": "Churned" if outcome else "Stayed", "customers": int(n)})
    return pd.DataFrame(rows)


def churn_by_category(df):
    """Customers and churn rate for each value of each category and yes/no column."""
    rows = []
    for col in CATEGORICAL + BINARY:
        g = df.groupby(col)[TARGET].agg(customers="size", churn_rate="mean")
        for value, r in g.iterrows():
            rows.append({"feature": col, "value": str(value), "customers": int(r["customers"]), "churn_rate": round(float(r["churn_rate"]), 4)})
    return pd.DataFrame(rows)


def churn_by_bins(df):
    """Customers and churn rate in the bins listed in CHURN_BINS."""
    rows = []
    for col, (edges, labels) in CHURN_BINS.items():
        key = pd.cut(df[col], bins=edges, labels=labels, include_lowest=True)
        g = df.groupby(key, observed=True)[TARGET].agg(customers="size", churn_rate="mean")
        for label, r in g.iterrows():
            rows.append({"feature": col, "bin": str(label), "customers": int(r["customers"]), "churn_rate": round(float(r["churn_rate"]), 4)})
    return pd.DataFrame(rows)


def correlations(df):
    """Spearman correlation of the numeric, yes/no and target columns, in long format (one row per pair)."""
    cols = NUMERIC + BINARY + [TARGET]
    corr = df[cols].corr(method="spearman")
    return corr.stack().rename("correlation").round(3).rename_axis(["feature_x", "feature_y"]).reset_index()


def _thin(x, y, points=300):
    """Keep about `points` evenly spaced points of a curve so the file stays small."""
    keep = np.unique(np.linspace(0, len(x) - 1, points).astype(int))
    return x[keep], y[keep]


def roc_and_pr(y_true, scores):
    """ROC and precision-recall curve points for the test rows."""
    fpr, tpr, _ = roc_curve(y_true, scores)
    prec, rec, _ = precision_recall_curve(y_true, scores)
    fpr, tpr = _thin(fpr, tpr)
    rec, prec = _thin(rec[:-1], prec[:-1])  # the last point (recall 0, precision 1) is only a plotting convention
    roc = pd.DataFrame({"false_positive_rate": fpr.round(4), "recall": tpr.round(4)})
    pr = pd.DataFrame({"recall": rec.round(4), "precision": prec.round(4)})
    return roc, pr


def score_groups(y_true, scores, groups=10):
    """Actual churn rate in equal-sized groups of customers ranked by score (group 10 = highest scores)."""
    d = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(scores)})
    d["group"] = pd.qcut(d["p"].rank(method="first"), groups, labels=range(1, groups + 1))
    t = d.groupby("group", observed=True).agg(customers=("y", "size"), average_score=("p", "mean"), churn_rate=("y", "mean")).round(4)
    return t.reset_index().astype({"group": int})


def risk_score_bins(scores, y_true, high_cutoff):
    """Observed churn rate in score ranges, with the High cut-off added as a bin edge."""
    t = churn_by_score_bin(scores, y_true, SCORE_EDGES, extra_edges=[high_cutoff])
    return t.rename_axis("score_range").reset_index().round(4)


def build_all():
    """Write every chart-data file and return the list of paths."""
    df = pd.read_csv(CLEAN_CSV)
    risk = pd.read_csv(RISK_CSV)
    merged = risk.merge(df[[ID_COL, TARGET]], on=ID_COL, how="inner", validate="one_to_one")
    test = merged[merged["split"] == "test"]
    roc, pr = roc_and_pr(test[TARGET], test["churn_probability"])
    high_cutoff = json.loads(BANDS_JSON.read_text())["cutoffs"]["high"]
    files = {
        "class_balance": class_balance(df),
        "histograms": histograms(df),
        "churn_by_category": churn_by_category(df),
        "churn_by_bins": churn_by_bins(df),
        "correlations": correlations(df),
        "roc_curve": roc,
        "pr_curve": pr,
        "score_groups": score_groups(test[TARGET], test["churn_probability"]),
        "risk_score_bins": risk_score_bins(merged["churn_probability"], merged[TARGET], high_cutoff),
    }
    CHART_DATA_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, table in files.items():
        path = CHART_DATA_DIR / f"{name}.csv"
        table.to_csv(path, index=False)
        paths.append(path)
    return paths


if __name__ == "__main__":
    for p in build_all():
        print(p.relative_to(REPORTS_DIR.parent), f"{p.stat().st_size / 1024:.1f} KB")
