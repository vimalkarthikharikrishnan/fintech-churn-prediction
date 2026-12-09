"""Phase 2 - statistical significance tests of each feature against churn_90d.

Why these tests
    * Categorical / binary feature vs a binary target -> chi-square test of independence.
      Effect size: Cramer's V (0 = unrelated, 1 = perfectly related).
    * Numeric feature vs a binary target -> Mann-Whitney U test (does not assume a normal
      distribution; the money and count columns are strongly right-skewed, so a t-test would be a poor fit).
      Effect size: AUC = P(a churned customer has a larger value than a stayed one); 0.5 = no difference.
      This single-feature AUC is also used as a quick check for data leakage (a value near 1.0 would be suspicious).
    * With 100,000 rows almost every test is "significant", so the effect size is what tells us whether a
      difference matters. p-values are Bonferroni-corrected for the number of tests run.
"""
import numpy as np
import pandas as pd
from scipy import stats

from src.config import BINARY, CATEGORICAL, NUMERIC, TARGET

ALPHA = 0.05


def cramers_v(chi2, n, table_shape):
    """Cramer's V from a chi-square statistic, sample size and the contingency-table shape."""
    r, c = table_shape
    return float(np.sqrt(chi2 / (n * (min(r, c) - 1))))


def chi_square_test(df, col, target=TARGET):
    """Chi-square test of independence between a categorical column and the binary target."""
    sub = df[[col, target]].dropna()
    table = pd.crosstab(sub[col], sub[target])
    chi2, p, dof, _ = stats.chi2_contingency(table)
    return {
        "feature": col,
        "test": "chi-square",
        "statistic": float(chi2),
        "p_value": float(p),
        "effect_size": cramers_v(chi2, int(table.values.sum()), table.shape),
        "effect_name": "Cramer's V",
    }


def mann_whitney_test(df, col, target=TARGET):
    """Mann-Whitney U test of a numeric column between churned (1) and not churned (0) customers."""
    sub = df[[col, target]].dropna()      # missing values are left out of this feature's test, not imputed
    churned = sub.loc[sub[target] == 1, col]
    stayed = sub.loc[sub[target] == 0, col]
    u, p = stats.mannwhitneyu(churned, stayed, alternative="two-sided")
    return {
        "feature": col,
        "test": "Mann-Whitney U",
        "statistic": float(u),
        "p_value": float(p),
        "effect_size": float(u / (len(churned) * len(stayed))),
        "effect_name": "AUC",
        "median_churned": float(churned.median()),
        "median_stayed": float(stayed.median()),
    }


def label_effect(effect_name, value):
    """Plain-words strength of an effect, using the usual cut-offs (Cohen for V, Vargha-Delaney for AUC)."""
    if effect_name == "AUC":
        d = abs(value - 0.5)
        cuts = [(0.06, "negligible"), (0.14, "small"), (0.21, "medium")]
    else:
        d = value
        cuts = [(0.1, "negligible"), (0.3, "small"), (0.5, "medium")]
    for limit, name in cuts:
        if d < limit:
            return name
    return "large"


def run_all_tests(df, categorical=None, numeric=None, binary=None, alpha=ALPHA):
    """Run every test, Bonferroni-correct the p-values, and return one tidy table."""
    categorical = CATEGORICAL if categorical is None else categorical
    numeric = NUMERIC if numeric is None else numeric
    binary = BINARY if binary is None else binary

    rows = [chi_square_test(df, c) for c in list(categorical) + list(binary)]
    rows += [mann_whitney_test(df, c) for c in numeric]
    out = pd.DataFrame(rows)
    out["p_bonferroni"] = (out["p_value"] * len(out)).clip(upper=1.0)
    out["significant"] = out["p_bonferroni"] < alpha
    out["strength"] = [label_effect(n, v) for n, v in zip(out["effect_name"], out["effect_size"])]
    out["distance_from_null"] = np.where(out["effect_name"] == "AUC", (out["effect_size"] - 0.5).abs(), out["effect_size"])
    return out.sort_values("distance_from_null", ascending=False).reset_index(drop=True)


def leakage_screen(results, auc_limit=0.9):
    """Features whose single-variable AUC is so extreme that they may leak the target."""
    auc = results[results["effect_name"] == "AUC"]
    return auc[(auc["effect_size"] > auc_limit) | (auc["effect_size"] < 1 - auc_limit)]["feature"].tolist()
