"""Phase 5 - evaluation, threshold optimisation and feature importance.

Run from the project root (after `python -m src.train`):
    python -m src.evaluate

Order of work (the test rows are touched only in step 3):
  1. Out-of-fold probabilities on the TRAINING rows (5-fold) for the final and the two challenger models.
  2. Choose the decision threshold on those out-of-fold predictions (maximum F1). Re-check the model choice.
  3. Score the 20% test rows ONCE with the saved model and that threshold.

Outputs
    models/threshold.json              chosen threshold, how it was chosen, scores at that threshold on training folds
    reports/test_metrics.json          the six metrics, confusion matrix and bootstrap intervals on the test rows
    reports/model_comparison_thresholds.csv   the three models compared at their own best threshold (training folds)
    reports/feature_importance.csv     coefficients (odds ratios) and permutation importance
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import cross_val_predict

from src.config import MODELS_DIR, RANDOM_STATE, REPORTS_DIR
from src.features import load_validated, split_data
from src.train import INFO_PATH, MODEL_PATH, get_tuned_models, make_cv

THRESHOLD_JSON = MODELS_DIR / "threshold.json"
TEST_METRICS_JSON = REPORTS_DIR / "test_metrics.json"
THRESHOLD_COMPARISON_CSV = REPORTS_DIR / "model_comparison_thresholds.csv"
IMPORTANCE_CSV = REPORTS_DIR / "feature_importance.csv"
THRESHOLD_TABLE_CSV = REPORTS_DIR / "threshold_table.csv"  # trade-off table used by the Streamlit app

COST_RATIOS = [2, 5, 10, 20]  # illustrative: one missed churner costs this many retention contacts


def confusion_counts(y_true, pred):
    """Count true/false positives and negatives."""
    y_true, pred = np.asarray(y_true), np.asarray(pred)
    return {
        "tp": int(((pred == 1) & (y_true == 1)).sum()),
        "fp": int(((pred == 1) & (y_true == 0)).sum()),
        "fn": int(((pred == 0) & (y_true == 1)).sum()),
        "tn": int(((pred == 0) & (y_true == 0)).sum()),
    }


def metrics_at(y_true, proba, threshold):
    """The six requirement metrics (accuracy, precision, recall, F1, ROC-AUC, PR-AUC) plus the confusion counts."""
    y_true, proba = np.asarray(y_true), np.asarray(proba)
    c = confusion_counts(y_true, (proba >= threshold).astype(int))
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "threshold": float(threshold),
        "accuracy": (tp + tn) / len(y_true),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "flagged_share": (tp + fp) / len(y_true),
        **c,
    }


def oof_probabilities(model, X, y, cv=None):
    """Out-of-fold churn scores: each row is scored by a model that never saw it."""
    cv = cv or make_cv()
    return cross_val_predict(clone(model), X, y, cv=cv, method="predict_proba")[:, 1]


def threshold_sweep(y_true, proba):
    """Precision, recall and F1 at every useful threshold (exact, from the precision-recall curve)."""
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    precision, recall = precision[:-1], recall[:-1]  # the last point has no threshold
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(precision), where=(precision + recall) > 0)
    return pd.DataFrame({"threshold": thresholds, "precision": precision, "recall": recall, "f1": f1})


def threshold_table(y_true, proba, start=0.30, stop=0.95, step=0.01):
    """Precision, recall and share flagged on a regular threshold grid (small file for the app's threshold slider)."""
    rows = []
    for thr in np.round(np.arange(start, stop + step / 2, step), 2):
        m = metrics_at(y_true, proba, thr)
        rows.append({"threshold": thr, "precision": m["precision"], "recall": m["recall"], "flagged_share": m["flagged_share"]})
    return pd.DataFrame(rows).round(4)


def best_threshold(y_true, proba):
    """Threshold with the highest F1. Returns (threshold, sweep table)."""
    sweep = threshold_sweep(y_true, proba)
    best = sweep.loc[sweep["f1"].idxmax(), "threshold"]
    return round(float(best), 4), sweep


def cost_optimal_thresholds(y_true, proba, ratios=COST_RATIOS):
    """Illustrative only: threshold that minimises (ratio x missed churners + wrongly contacted customers).

    The real ratio is a business input that the requirement document does not give.
    """
    y_true, proba = np.asarray(y_true), np.asarray(proba)
    sweep = threshold_sweep(y_true, proba)
    n_pos = int(y_true.sum())
    flagged = len(proba) - np.searchsorted(np.sort(proba), sweep["threshold"].to_numpy(), side="left")
    tp = (sweep["recall"].to_numpy() * n_pos).round()
    fp = flagged - tp
    fn = n_pos - tp
    rows = []
    for k in ratios:
        i = int(np.argmin(k * fn + fp))
        rows.append(
            {
                "missed_churner_costs_x_contacts": k,
                "threshold": round(float(sweep.loc[i, "threshold"]), 4),
                "recall": sweep.loc[i, "recall"],
                "precision": sweep.loc[i, "precision"],
                "flagged_share": flagged[i] / len(y_true),
            }
        )
    return pd.DataFrame(rows).set_index("missed_churner_costs_x_contacts")


def bootstrap_ci(y_true, proba, threshold, n_boot=1000, seed=RANDOM_STATE):
    """95% percentile intervals for the six metrics, resampling customers with replacement."""
    y_true, proba = np.asarray(y_true), np.asarray(proba)
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        m = metrics_at(y_true[idx], proba[idx], threshold)
        rows.append({k: m[k] for k in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]})
    draws = pd.DataFrame(rows)
    return {c: [float(draws[c].quantile(0.025)), float(draws[c].quantile(0.975))] for c in draws}


def f1_at(y_true, proba, threshold):
    """F1 only (fast, used inside bootstraps)."""
    pred = proba >= threshold
    tp = int((pred & (y_true == 1)).sum())
    denom = 2 * tp + int((pred & (y_true == 0)).sum()) + int((~pred & (y_true == 1)).sum())
    return 2 * tp / denom if denom else 0.0


def paired_bootstrap_diff(y_true, proba_a, thr_a, proba_b, thr_b, n_boot=1000, seed=RANDOM_STATE):
    """F1(a) - F1(b) on the same resampled customers. Returns (mean difference, 95% interval)."""
    y_true, a, b = np.asarray(y_true), np.asarray(proba_a), np.asarray(proba_b)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        diffs.append(f1_at(y_true[idx], a[idx], thr_a) - f1_at(y_true[idx], b[idx], thr_b))
    diffs = np.array(diffs)
    return float(diffs.mean()), [float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))]


def calibration_table(y_true, proba, bins=10):
    """Average predicted score against actual churn rate in score-ranked groups of equal size."""
    df = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(proba)})
    df["group"] = pd.qcut(df["p"].rank(method="first"), bins, labels=range(1, bins + 1))
    out = df.groupby("group", observed=True).agg(customers=("y", "size"), avg_score=("p", "mean"), actual_churn_rate=("y", "mean"))
    return out


def coefficient_table(model):
    """Logistic Regression coefficients on the model's input features, with odds ratios.

    Numeric features are standardised, so a coefficient is the effect of a 1-standard-deviation increase; one-hot columns are 0/1.
    """
    names = model.named_steps["prep"].get_feature_names_out()
    coef = model.named_steps["clf"].coef_[0]
    table = pd.DataFrame({"feature": names, "coefficient": coef, "odds_ratio": np.exp(coef)})
    return table.reindex(table["coefficient"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def permutation_table(model, X, y, n_repeats=10):
    """How much PR-AUC drops when one original input column is shuffled (15 columns, so easy to explain)."""
    res = permutation_importance(
        model, X, y, scoring="average_precision", n_repeats=n_repeats, random_state=RANDOM_STATE, n_jobs=1
    )
    table = pd.DataFrame(
        {"feature": X.columns, "pr_auc_drop": res.importances_mean, "pr_auc_drop_std": res.importances_std}
    )
    return table.sort_values("pr_auc_drop", ascending=False).reset_index(drop=True)


def main():
    """Pick the threshold, score the test rows once and save the results."""
    info = json.loads(INFO_PATH.read_text())
    X_train, X_test, y_train, y_test = split_data(load_validated())
    final = joblib.load(MODEL_PATH)
    final_name = info["model"]

    print("1/3 out-of-fold scores on the training rows ...")
    tuned = get_tuned_models(info["tuned_settings_all_models"])
    oof = {name: oof_probabilities(model, X_train, y_train) for name, model in tuned.items()}

    rows, thresholds = [], {}
    for name, proba in oof.items():
        thr, _ = best_threshold(y_train, proba)
        thresholds[name] = thr
        m = metrics_at(y_train, proba, thr)
        rows.append({"model": name, **{k: m[k] for k in ["threshold", "precision", "recall", "f1", "roc_auc", "pr_auc", "flagged_share"]}})
    comparison = pd.DataFrame(rows).set_index("model").round(4)
    print(comparison)

    print("2/3 threshold and model check ...")
    challengers = [n for n in oof if n != final_name]
    paired = {}
    for name in challengers:
        mean, ci = paired_bootstrap_diff(y_train, oof[name], thresholds[name], oof[final_name], thresholds[final_name])
        paired[name] = {"f1_minus_final_mean": round(mean, 4), "ci95": [round(c, 4) for c in ci]}
        print(f"  {name} minus {final_name}: F1 {mean:+.4f}, 95% interval {ci[0]:+.4f} to {ci[1]:+.4f}")

    thr = thresholds[final_name]
    at_thr = metrics_at(y_train, oof[final_name], thr)
    THRESHOLD_JSON.write_text(
        json.dumps(
            {
                "model": final_name,
                "threshold": thr,
                "criterion": "maximum F1 on out-of-fold predictions of the training rows",
                "training_folds_at_threshold": {k: round(v, 4) for k, v in at_thr.items() if k in ["precision", "recall", "f1", "flagged_share"]},
                "challenger_f1_minus_final_paired_bootstrap": paired,
                "cost_sensitivity_illustrative": json.loads(
                    cost_optimal_thresholds(y_train, oof[final_name]).round(4).to_json(orient="index")
                ),
            },
            indent=2,
        )
    )
    comparison.to_csv(THRESHOLD_COMPARISON_CSV)
    threshold_table(y_train, oof[final_name]).to_csv(THRESHOLD_TABLE_CSV, index=False)

    print("3/3 one evaluation on the test rows ...")
    p_test = final.predict_proba(X_test)[:, 1]
    tuned_m = metrics_at(y_test, p_test, thr)
    default_m = metrics_at(y_test, p_test, 0.5)
    ci = bootstrap_ci(y_test, p_test, thr)
    TEST_METRICS_JSON.write_text(
        json.dumps({"threshold": thr, "at_chosen_threshold": tuned_m, "at_default_0.5": default_m, "bootstrap_95_ci_at_chosen_threshold": ci}, indent=2)
    )
    print({k: round(v, 3) for k, v in tuned_m.items() if k in ["precision", "recall", "f1", "roc_auc", "pr_auc"]})

    coefs = coefficient_table(final).assign(kind="coefficient")
    perm = permutation_table(final, X_test, y_test).assign(kind="permutation")
    pd.concat([coefs, perm], ignore_index=True).to_csv(IMPORTANCE_CSV, index=False)
    print("saved threshold.json, test_metrics.json, model_comparison_thresholds.csv, threshold_table.csv, feature_importance.csv")


if __name__ == "__main__":
    main()
