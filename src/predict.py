"""Phase 6 - customer risk scoring (risk score, High/Medium/Low band, main drivers) and the CSV export.

Run from the project root (after `python -m src.train` and `python -m src.evaluate`):
    python -m src.predict

Band rule (written in code, evidence in notebooks/06_risk_scoring.ipynb):
    High    score >= the F1-optimised threshold from Phase 5   (about 6% of customers)
    Medium  score >= 0.5 and below that threshold             (scores below 0.5 churn less than the 5% average)
    Low     score <  0.5

The score is a RANKING score, not a probability: class weights push scores upward (average score 0.42, real churn 5%).
The honest reading of a band is its observed churn rate, which is saved next to the cut-offs.

Every customer in the CSV is scored by a model that never saw them: training customers by their out-of-fold model,
test customers by the final model.

Outputs
    models/risk_bands.json                   cut-offs, observed churn per band, reference means for the driver explanation
    reports/predictions/customer_risk.csv    one row per customer: id, split, churn_probability, risk_band, flagged, top_drivers
    reports/risk_summary.json                customers, share, observed churn and share of churners per band
"""
import json

import joblib
import numpy as np
import pandas as pd

from src.config import CATEGORICAL, ID_COL, MODELS_DIR, PREDICTIONS_DIR, REPORTS_DIR, TARGET
from src.evaluate import THRESHOLD_JSON, oof_probabilities
from src.features import FEATURES, load_validated, split_data
from src.train import MODEL_PATH

BANDS_JSON = MODELS_DIR / "risk_bands.json"
RISK_CSV = PREDICTIONS_DIR / "customer_risk.csv"
SUMMARY_JSON = REPORTS_DIR / "risk_summary.json"

BAND_ORDER = ["Low", "Medium", "High"]
MEDIUM_CUT = 0.5
MIN_CONTRIBUTION = 0.10  # a feature is listed as a driver only if it adds at least this much (log-odds) over the average customer
NO_DRIVER = "none"


def make_cutoffs(threshold, medium_cut=MEDIUM_CUT):
    """Score limits for the bands: Medium starts at medium_cut, High at the chosen threshold."""
    if not 0 < medium_cut < threshold < 1:
        raise ValueError("Need 0 < medium cut-off < high cut-off < 1.")
    return {"medium": float(medium_cut), "high": float(threshold)}


def assign_band(scores, cutoffs):
    """Low / Medium / High for each score (a score equal to a cut-off goes to the higher band)."""
    scores = np.asarray(scores, dtype=float)
    return np.where(scores >= cutoffs["high"], "High", np.where(scores >= cutoffs["medium"], "Medium", "Low"))


def check_inputs(X):
    """Return X with exactly the 15 model inputs in the right order. Missing values are allowed (the pipeline fills them)."""
    missing = [c for c in FEATURES if c not in X.columns]
    if missing:
        raise ValueError(f"Missing input columns: {missing}")
    return X[FEATURES]


def _source_column(feature_name):
    """'employment_type_Unknown' -> 'employment_type'; numeric and binary names are returned unchanged."""
    for col in CATEGORICAL:
        if feature_name.startswith(col + "_"):
            return col
    return feature_name


def reference_means(model, X_train):
    """Mean of every transformed feature on the training rows (the 'average customer' used to explain scores)."""
    prep = model.named_steps["prep"]
    matrix = prep.transform(check_inputs(X_train))
    return dict(zip(prep.get_feature_names_out(), matrix.mean(axis=0).astype(float)))


def contributions(model, X, means):
    """Log-odds contribution of each ORIGINAL input column relative to the average customer (Logistic Regression only)."""
    prep, clf = model.named_steps["prep"], model.named_steps["clf"]
    names = list(prep.get_feature_names_out())
    ref = np.array([means[n] for n in names])
    raw = (prep.transform(check_inputs(X)) - ref) * clf.coef_[0]
    frame = pd.DataFrame(raw, columns=names, index=X.index)
    return frame.T.groupby(_source_column).sum().T


def top_drivers(model, X, means, top_k=3):
    """For each customer, the inputs that push risk up the most (comma separated; 'none' if nothing stands out)."""
    contrib = contributions(model, X, means)
    cols = contrib.columns.to_numpy()
    values = contrib.to_numpy()
    order = np.argsort(-values, axis=1)[:, :top_k]
    out = []
    for i in range(len(values)):
        picked = [cols[j] for j in order[i] if values[i, j] >= MIN_CONTRIBUTION]
        out.append(", ".join(picked) if picked else NO_DRIVER)
    return pd.Series(out, index=X.index, name="top_drivers")


def score_frame(model, X, cutoffs, means, top_k=3):
    """Risk score, band, flag and main drivers for every row of X."""
    X = check_inputs(X)
    scores = model.predict_proba(X)[:, 1]
    return pd.DataFrame(
        {
            "churn_probability": scores.round(4),
            "risk_band": assign_band(scores, cutoffs),
            "flagged": scores >= cutoffs["high"],
            "top_drivers": top_drivers(model, X, means, top_k).to_numpy(),
        },
        index=X.index,
    )


def band_summary(scores, y, cutoffs):
    """Customers, share, observed churn rate and share of all churners for each band."""
    d = pd.DataFrame({"band": assign_band(scores, cutoffs), "y": np.asarray(y)})
    g = d.groupby("band")["y"].agg(["size", "sum", "mean"]).reindex(BAND_ORDER).fillna(0)
    return pd.DataFrame(
        {
            "customers": g["size"].astype(int),
            "share_of_customers": g["size"] / len(d),
            "observed_churn_rate": g["mean"],
            "share_of_all_churners": g["sum"] / max(d["y"].sum(), 1),
        }
    )


def load_artifacts():
    """Model, risk-band cut-offs and reference means, as needed by the app."""
    for path in (MODEL_PATH, BANDS_JSON):
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run `python -m src.train`, `python -m src.evaluate` and `python -m src.predict` first.")
    bands = json.loads(BANDS_JSON.read_text())
    return joblib.load(MODEL_PATH), bands["cutoffs"], bands["reference_means"]


def predict_one(record, model, cutoffs, means):
    """Score a single customer given as a dict of the 15 inputs. Returns a dict."""
    row = score_frame(model, pd.DataFrame([record]), cutoffs, means).iloc[0]
    return {"churn_probability": float(row["churn_probability"]), "risk_band": row["risk_band"], "flagged": bool(row["flagged"]), "top_drivers": row["top_drivers"]}


def score_all_customers(model, df, X_train, X_test, y_train, cutoffs, means):
    """Score every customer with a model that never saw them. Returns the export table and the (score, label) arrays."""
    oof = pd.Series(oof_probabilities(model, X_train, y_train), index=X_train.index)
    test_scores = pd.Series(model.predict_proba(X_test)[:, 1], index=X_test.index)
    scores = pd.concat([oof, test_scores]).reindex(df.index)

    drivers = top_drivers(model, check_inputs(df[FEATURES]), means)
    table = pd.DataFrame(
        {
            ID_COL: df[ID_COL],
            "split": np.where(df.index.isin(X_test.index), "test", "train"),
            "churn_probability": scores.round(4),
            "risk_band": assign_band(scores, cutoffs),
            "flagged": scores >= cutoffs["high"],
            "top_drivers": drivers,
        }
    )
    return table, scores


def main():
    """Score every customer and save the risk report and band summary."""
    threshold = json.loads(THRESHOLD_JSON.read_text())["threshold"]
    cutoffs = make_cutoffs(threshold)
    df = load_validated()
    X_train, X_test, y_train, y_test = split_data(df)
    model = joblib.load(MODEL_PATH)
    means = reference_means(model, X_train)

    table, scores = score_all_customers(model, df, X_train, X_test, y_train, cutoffs, means)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(RISK_CSV, index=False)

    labels = df[TARGET]
    is_test = table["split"].eq("test")
    summary = {
        "cutoffs": cutoffs,
        "all_customers": band_summary(scores, labels, cutoffs).round(4).to_dict(orient="index"),
        "training_customers_out_of_fold": band_summary(scores[~is_test], labels[~is_test], cutoffs).round(4).to_dict(orient="index"),
        "test_customers": band_summary(scores[is_test], labels[is_test], cutoffs).round(4).to_dict(orient="index"),
        "overall_churn_rate": round(float(labels.mean()), 4),
    }
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2))
    BANDS_JSON.write_text(
        json.dumps(
            {
                "cutoffs": cutoffs,
                "rule": "High: score >= F1 threshold; Medium: score >= 0.5 and below it; Low: score < 0.5",
                "score_is_probability": False,
                "observed_churn_rate_by_band_training_out_of_fold": {b: v["observed_churn_rate"] for b, v in summary["training_customers_out_of_fold"].items()},
                "observed_churn_rate_by_band_test": {b: v["observed_churn_rate"] for b, v in summary["test_customers"].items()},
                "reference_means": {k: round(v, 6) for k, v in means.items()},
            },
            indent=2,
        )
    )
    print(pd.DataFrame(summary["all_customers"]).T.round(3))
    print(f"saved {RISK_CSV.name} ({len(table):,} rows), {BANDS_JSON.name}, {SUMMARY_JSON.name}")


if __name__ == "__main__":
    main()
