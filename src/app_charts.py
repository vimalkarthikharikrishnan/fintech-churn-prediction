"""Interactive charts for the Streamlit app's Charts tab (Altair, which ships with Streamlit).

Each chart is drawn from the small files in reports/chart_data/ and reports/, so the app needs no customer data.
Hover over any bar, point or cell to see its exact values. Every builder takes the loaded results (`ctx`) and an optional
`feature` (for charts that have a second dropdown) and returns a list of Altair charts; the app puts them side by side.
"""
import altair as alt
import pandas as pd

from src.chart_data import CHART_DATA_DIR
from src.config import BINARY, CATEGORICAL, NUMERIC, REPORTS_DIR
from src.predict import BAND_ORDER

STAYED, CHURNED, GREY = "#4C78A8", "#E45756", "#9aa5b1"
BAND_COLOURS = {"Low": "#2da44e", "Medium": "#d4a72c", "High": "#d1242f"}
HEIGHT = 300  # every chart is this tall, so it fits on a normal screen without scrolling
OVERALL_CHURN = 0.05


def _read(name):
    """One of the small chart-data CSV files."""
    return pd.read_csv(CHART_DATA_DIR / f"{name}.csv")


def _rule(value, label=None, colour=CHURNED, axis="y"):
    """A dashed reference line, for example the overall churn rate. A label is drawn only when one is given."""
    position = alt.Y("v:Q") if axis == "y" else alt.X("v:Q")
    base = alt.Chart(pd.DataFrame({"v": [value], "label": [label]}))
    line = base.mark_rule(color=colour, strokeDash=[5, 4]).encode(position)
    if label is None:
        return line
    text = base.mark_text(color=colour, align="left", baseline="bottom", dx=4, dy=-3, fontSize=11).encode(position, text="label:N")
    return line + text


def _percent_axis(title):
    """A y axis showing percentages."""
    return alt.Axis(format="%", title=title)


# ---------------------------------------------------------------- the 14 charts
def class_balance(ctx, feature=None):
    """How many customers stayed and how many churned."""
    d = _read("class_balance")
    bars = alt.Chart(d).mark_bar(size=90).encode(
        x=alt.X("outcome:N", title=None, sort=["Stayed", "Churned"], axis=alt.Axis(labelAngle=0)),
        y=alt.Y("customers:Q", title="customers"),
        color=alt.Color("outcome:N", scale=alt.Scale(domain=["Stayed", "Churned"], range=[STAYED, CHURNED]), legend=None),
        tooltip=["outcome", alt.Tooltip("customers:Q", format=","), alt.Tooltip("share:Q", format=".1%")])
    labels = bars.mark_text(dy=-8, fontSize=12).encode(text=alt.Text("share:Q", format=".0%"))
    return [(bars + labels).properties(height=HEIGHT)]


def numeric_features(ctx, feature="age"):
    """Histogram of one numeric column, stacked by outcome."""
    d = _read("histograms")
    d = d[d["feature"] == feature]
    chart = alt.Chart(d).mark_bar().encode(
        x=alt.X("bin_start:Q", title=feature, scale=alt.Scale(zero=False)), x2="bin_end:Q",
        y=alt.Y("sum(customers):Q", title="customers"),
        color=alt.Color("outcome:N", scale=alt.Scale(domain=["Stayed", "Churned"], range=[STAYED, CHURNED]), legend=alt.Legend(title=None, orient="top")),
        tooltip=[alt.Tooltip("bin_start:Q", title="from"), alt.Tooltip("bin_end:Q", title="to"), "outcome", alt.Tooltip("customers:Q", format=",")])
    return [chart.properties(height=HEIGHT)]


def churn_by_category(ctx, feature="region"):
    """Churn rate for each value of one category column."""
    d = _read("churn_by_category")
    d = d[d["feature"] == feature]
    bars = alt.Chart(d).mark_bar(color=STAYED).encode(
        x=alt.X("value:N", title=feature, sort=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("churn_rate:Q", axis=_percent_axis("churn rate")),
        tooltip=["value", alt.Tooltip("customers:Q", format=","), alt.Tooltip("churn_rate:Q", format=".2%")])
    labels = bars.mark_text(dy=-8, fontSize=11).encode(text=alt.Text("churn_rate:Q", format=".1%"))
    return [(bars + labels + _rule(OVERALL_CHURN)).properties(height=HEIGHT)]


def _churn_by_bins(feature, axis_title):
    """Churn rate across the bins of one numeric column."""
    d = _read("churn_by_bins")
    d = d[d["feature"] == feature]
    order = d["bin"].tolist()
    bars = alt.Chart(d).mark_bar(color=STAYED).encode(
        x=alt.X("bin:N", title=axis_title, sort=order, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("churn_rate:Q", axis=_percent_axis("churn rate")),
        tooltip=[alt.Tooltip("bin:N", title=axis_title), alt.Tooltip("customers:Q", format=","), alt.Tooltip("churn_rate:Q", format=".2%")])
    labels = bars.mark_text(dy=-8, fontSize=11).encode(text=alt.Text("churn_rate:Q", format=".1%"))
    return [(bars + labels + _rule(OVERALL_CHURN)).properties(height=HEIGHT)]


def churn_by_failed_payments(ctx, feature=None):
    """Churn rate by number of failed payments."""
    return _churn_by_bins("failed_payments_6m", "failed payments in the last 6 months")


def churn_by_tenure(ctx, feature=None):
    """Churn rate by account tenure. The dashed line is the overall churn rate of 5%."""
    return _churn_by_bins("account_tenure_months", "account tenure (months)")


def correlations(ctx, feature=None):
    """Spearman correlation heatmap."""
    d = _read("correlations")
    order = NUMERIC + BINARY + ["churn_90d"]
    base = alt.Chart(d).encode(
        x=alt.X("feature_x:N", sort=order, title=None, axis=alt.Axis(labelAngle=-40)),
        y=alt.Y("feature_y:N", sort=order, title=None))
    cells = base.mark_rect().encode(
        color=alt.Color("correlation:Q", scale=alt.Scale(scheme="redblue", domain=[-1, 1], reverse=True), legend=alt.Legend(title="correlation")),
        tooltip=["feature_x", "feature_y", alt.Tooltip("correlation:Q", format=".2f")])
    text = base.mark_text(fontSize=9).encode(text=alt.Text("correlation:Q", format=".2f"),
                                              color=alt.condition("abs(datum.correlation) > 0.5", alt.value("white"), alt.value("black")))
    return [(cells + text).properties(height=HEIGHT + 120)]


def statistical_tests(ctx, feature=None):
    """Effect size of every feature, red when significant after the Bonferroni correction."""
    d = pd.read_csv(REPORTS_DIR / "stat_tests_results.csv")
    # Cramer's V is already a distance from "no relation"; for an AUC the distance is |AUC - 0.5|.
    d["effect"] = d.apply(lambda r: r["effect_size"] if r["effect_name"] == "Cramer's V" else abs(r["effect_size"] - 0.5), axis=1).round(4)
    d["result"] = d["significant"].map({True: "significant", False: "not significant"})
    chart = alt.Chart(d).mark_bar().encode(
        y=alt.Y("feature:N", sort="-x", title=None),
        x=alt.X("effect:Q", title="effect size (Cramer's V for categories, |AUC - 0.5| for numbers)"),
        color=alt.Color("result:N", scale=alt.Scale(domain=["significant", "not significant"], range=[CHURNED, GREY]), legend=alt.Legend(title=None, orient="top")),
        tooltip=["feature", "test", alt.Tooltip("effect:Q", format=".3f"), "effect_name", alt.Tooltip("p_bonferroni:Q", format=".4f", title="p (Bonferroni)"), "strength"])
    return [chart.properties(height=HEIGHT + 100)]


def model_comparison(ctx, feature=None):
    """Cross-validated PR-AUC of the three models (before and after tuning), and the over-fitting check."""
    d = pd.read_csv(REPORTS_DIR / "model_comparison.csv")
    d["low"] = d["average_precision"] - d["average_precision_std"]
    d["high"] = d["average_precision"] + d["average_precision_std"]
    stage_colours = alt.Scale(domain=["baseline", "tuned"], range=[GREY, STAYED])
    bars = alt.Chart(d).mark_bar().encode(
        x=alt.X("model:N", title=None, axis=alt.Axis(labelAngle=0)), xOffset="stage:N",
        y=alt.Y("average_precision:Q", title="cross-validated PR-AUC (higher is better)"),
        color=alt.Color("stage:N", scale=stage_colours, legend=alt.Legend(title=None, orient="top")),
        tooltip=["model", "stage", alt.Tooltip("average_precision:Q", format=".3f"), alt.Tooltip("average_precision_std:Q", format=".3f", title="std"),
                 alt.Tooltip("roc_auc:Q", format=".3f"), alt.Tooltip("recall:Q", format=".3f"), alt.Tooltip("precision:Q", format=".3f")])
    errors = alt.Chart(d).mark_rule(color="black").encode(x="model:N", xOffset="stage:N", y="low:Q", y2="high:Q")
    tuned = d[d["stage"] == "tuned"].melt(id_vars="model", value_vars=["train_average_precision", "average_precision"], var_name="score", value_name="pr_auc")
    tuned["score"] = tuned["score"].map({"train_average_precision": "on training folds", "average_precision": "on held-out folds"})
    gap = alt.Chart(tuned).mark_bar().encode(
        x=alt.X("model:N", title=None, axis=alt.Axis(labelAngle=0)), xOffset="score:N",
        y=alt.Y("pr_auc:Q", title="PR-AUC"),
        color=alt.Color("score:N", scale=alt.Scale(range=[CHURNED, STAYED]), legend=alt.Legend(title="over-fitting check", orient="top")),
        tooltip=["model", "score", alt.Tooltip("pr_auc:Q", format=".3f")])
    return [(bars + errors).properties(height=HEIGHT), gap.properties(height=HEIGHT)]


def choosing_threshold(ctx, feature=None):
    """Precision, recall and F1 across thresholds, with the chosen and default thresholds marked."""
    t = ctx["threshold_table"].copy()
    t["f1"] = (2 * t["precision"] * t["recall"] / (t["precision"] + t["recall"])).round(4)
    long = t.melt(id_vars="threshold", value_vars=["recall", "precision", "f1"], var_name="measure", value_name="value")
    lines = alt.Chart(long).mark_line(strokeWidth=2.5).encode(
        x=alt.X("threshold:Q", title="threshold (flag a customer if the score is at least this)", scale=alt.Scale(zero=False), axis=alt.Axis(tickCount=14)),
        y=alt.Y("value:Q", scale=alt.Scale(domain=[0, 1]), title=None),
        color=alt.Color("measure:N", scale=alt.Scale(domain=["recall", "precision", "f1"], range=["#2da44e", STAYED, "black"]), legend=alt.Legend(title=None, orient="top")),
        tooltip=["measure", alt.Tooltip("threshold:Q", format=".2f"), alt.Tooltip("value:Q", format=".3f")])
    chosen = _rule(ctx["threshold"], f"chosen {ctx['threshold']:.4f} (best F1)", axis="x")
    return [(lines + chosen).properties(height=HEIGHT)]


def roc_and_pr(ctx, feature=None):
    """ROC curve and precision-recall curve of the final model on the test rows."""
    roc = _read("roc_curve")
    diagonal = pd.DataFrame({"false_positive_rate": [0, 1], "recall": [0, 1]})
    roc_chart = alt.Chart(roc).mark_line(color=STAYED, strokeWidth=2.5).encode(
        x=alt.X("false_positive_rate:Q", title="false positive rate"), y=alt.Y("recall:Q", title="recall"),
        tooltip=[alt.Tooltip("false_positive_rate:Q", format=".3f"), alt.Tooltip("recall:Q", format=".3f")])
    guess = alt.Chart(diagonal).mark_line(color=GREY, strokeDash=[5, 4]).encode(x="false_positive_rate:Q", y="recall:Q")
    pr = _read("pr_curve")
    pr_chart = alt.Chart(pr).mark_line(color=STAYED, strokeWidth=2.5).encode(
        x=alt.X("recall:Q", title="recall"), y=alt.Y("precision:Q", title="precision", scale=alt.Scale(domain=[0, 1])),
        tooltip=[alt.Tooltip("recall:Q", format=".3f"), alt.Tooltip("precision:Q", format=".3f")])
    baseline = _rule(OVERALL_CHURN, colour=GREY)
    return [(roc_chart + guess).properties(height=HEIGHT, title="ROC curve (test rows)"),
            (pr_chart + baseline).properties(height=HEIGHT, title="Precision-recall curve (test rows)")]


def _confusion_chart(m, title):
    """One confusion matrix as a coloured grid with the customer counts."""
    total = m["tp"] + m["fp"] + m["fn"] + m["tn"]
    cells = pd.DataFrame([
        {"actual": "Churned", "predicted": "Flagged", "customers": m["tp"], "kind": "correct"},
        {"actual": "Churned", "predicted": "Not flagged", "customers": m["fn"], "kind": "missed churner"},
        {"actual": "Stayed", "predicted": "Flagged", "customers": m["fp"], "kind": "unneeded contact"},
        {"actual": "Stayed", "predicted": "Not flagged", "customers": m["tn"], "kind": "correct"}])
    cells["share"] = cells["customers"] / total
    base = alt.Chart(cells).encode(
        x=alt.X("predicted:N", sort=["Flagged", "Not flagged"], title=None, axis=alt.Axis(labelAngle=0, orient="top")),
        y=alt.Y("actual:N", sort=["Churned", "Stayed"], title="actual"))
    grid = base.mark_rect(stroke="white", strokeWidth=3).encode(
        color=alt.Color("kind:N", scale=alt.Scale(domain=["correct", "missed churner", "unneeded contact"], range=["#cfe3f5", "#f6c8c7", "#fbe3b5"]), legend=None),
        tooltip=["actual", "predicted", alt.Tooltip("customers:Q", format=","), alt.Tooltip("share:Q", format=".1%"), "kind"])
    text = base.mark_text(fontSize=15, fontWeight="bold").encode(text=alt.Text("customers:Q", format=","))
    return (grid + text).properties(height=HEIGHT - 40, title=title)


def confusion_matrices(ctx, feature=None):
    """Confusion matrices of the test rows at the chosen threshold and at the default 0.5."""
    chosen, default = ctx["test"]["at_chosen_threshold"], ctx["test"]["at_default_0.5"]
    return [_confusion_chart(chosen, f"At the chosen threshold {chosen['threshold']:.4f}"),
            _confusion_chart(default, "At the default threshold 0.5")]


def score_groups(ctx, feature=None):
    """Observed churn in ten equal groups of test customers, ordered by score."""
    d = _read("score_groups")
    bars = alt.Chart(d).mark_bar(color=STAYED).encode(
        x=alt.X("group:O", title="score group (1 = lowest scores, 10 = highest)", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("churn_rate:Q", axis=_percent_axis("actual churn rate")),
        tooltip=["group", alt.Tooltip("customers:Q", format=","), alt.Tooltip("average_score:Q", format=".3f", title="average score"), alt.Tooltip("churn_rate:Q", format=".2%")])
    labels = bars.mark_text(dy=-8, fontSize=11).encode(text=alt.Text("churn_rate:Q", format=".1%"))
    return [(bars + labels + _rule(OVERALL_CHURN)).properties(height=HEIGHT)]


def permutation_chart(ctx, top=10):
    """Bars of how much PR-AUC drops on the test rows when one input is shuffled (bigger drop = the model relies on it more)."""
    perm = ctx["permutation"].sort_values("pr_auc_drop", ascending=False).head(top)
    return alt.Chart(perm).mark_bar(color=STAYED).encode(
        y=alt.Y("feature:N", sort="-x", title=None),
        x=alt.X("pr_auc_drop:Q", title="PR-AUC lost when the feature is shuffled"),
        tooltip=["feature", alt.Tooltip("pr_auc_drop:Q", format=".4f")])


def feature_importance(ctx, feature=None, top=10):
    """The strongest model coefficients, and the features whose removal hurts PR-AUC most."""
    coef = ctx["coefficients"].copy()
    coef["effect"] = coef["coefficient"].apply(lambda c: "raises churn risk" if c > 0 else "lowers churn risk")
    coef = coef.reindex(coef["coefficient"].abs().sort_values(ascending=False).index).head(top)
    coef_chart = alt.Chart(coef).mark_bar().encode(
        y=alt.Y("feature:N", sort=alt.EncodingSortField("coefficient", order="descending"), title=None),
        x=alt.X("coefficient:Q", title="model coefficient"),
        color=alt.Color("effect:N", scale=alt.Scale(domain=["raises churn risk", "lowers churn risk"], range=[CHURNED, STAYED]), legend=alt.Legend(title=None, orient="top")),
        tooltip=["feature", alt.Tooltip("coefficient:Q", format=".3f"), alt.Tooltip("odds_ratio:Q", format=".2f", title="odds ratio")])
    return [coef_chart.properties(height=HEIGHT, title="Model coefficients (largest)"), permutation_chart(ctx, top).properties(height=HEIGHT, title="Permutation importance")]


def risk_bands(ctx, feature=None):
    """Observed churn by score range, and by risk band for training folds and test rows."""
    d = _read("risk_score_bins")
    high, medium = ctx["summary"]["cutoffs"]["high"], ctx["summary"]["cutoffs"]["medium"]
    d["band"] = d["left"].apply(lambda left: "High" if left >= high - 1e-9 else "Medium" if left >= medium - 1e-9 else "Low")
    bins = alt.Chart(d).mark_bar().encode(
        x=alt.X("score_range:N", sort=d["score_range"].tolist(), title="risk score range", axis=alt.Axis(labelAngle=-45)),
        y=alt.Y("churn_rate:Q", axis=_percent_axis("observed churn rate")),
        color=alt.Color("band:N", scale=alt.Scale(domain=BAND_ORDER, range=[BAND_COLOURS[b] for b in BAND_ORDER]), legend=alt.Legend(title=None, orient="top")),
        tooltip=["score_range", "band", alt.Tooltip("customers:Q", format=","), alt.Tooltip("churn_rate:Q", format=".2%")])
    rows = [{"band": b, "customers_in": key, "churn_rate": ctx["summary"][source][b]["observed_churn_rate"], "customers": ctx["summary"][source][b]["customers"]}
            for key, source in (("training folds", "training_customers_out_of_fold"), ("test rows", "test_customers")) for b in BAND_ORDER]
    by_band = alt.Chart(pd.DataFrame(rows)).mark_bar().encode(
        x=alt.X("band:N", sort=BAND_ORDER, title=None, axis=alt.Axis(labelAngle=0)), xOffset="customers_in:N",
        y=alt.Y("churn_rate:Q", axis=_percent_axis("observed churn rate")),
        color=alt.Color("customers_in:N", scale=alt.Scale(range=[GREY, STAYED]), legend=alt.Legend(title=None, orient="top")),
        tooltip=["band", "customers_in", alt.Tooltip("customers:Q", format=","), alt.Tooltip("churn_rate:Q", format=".2%")])
    labels = by_band.mark_text(dy=-8, fontSize=10).encode(text=alt.Text("churn_rate:Q", format=".1%"))
    return [(bins + _rule(OVERALL_CHURN)).properties(height=HEIGHT, title="Churn rate by risk score"),
            (by_band + labels).properties(height=HEIGHT, title="Observed churn by risk band")]


# title -> (caption, builder, options of the second dropdown or None)
CHARTS = {
    "Class balance": ("Share of customers who churned within 90 days.", class_balance, None),
    "Numeric features": ("Distribution of one numeric input, split into stayed and churned. Pick the feature below.", numeric_features, NUMERIC),
    "Churn by category": ("Churn rate for each value of one category. The dashed line is the overall 5%. Pick the feature below.", churn_by_category, CATEGORICAL + BINARY),
    "Churn by failed payments": ("Churn rate as failed payments increase. The dashed line is the overall churn rate of 5%.", churn_by_failed_payments, None),
    "Churn by tenure": ("Churn rate by account tenure. The dashed line is the overall churn rate of 5%.", churn_by_tenure, None),
    "Correlations": ("Spearman correlation of the numeric inputs, the yes/no inputs and churn. Red is positive, blue is negative.", correlations, None),
    "Statistical tests": ("Effect size of each feature on churn. Red means significant after the Bonferroni correction.", statistical_tests, None),
    "Model comparison": ("Left: cross-validated PR-AUC before and after tuning (black lines are one standard deviation). Right: training against held-out score; a big gap means over-fitting.", model_comparison, None),
    "Choosing the threshold": ("Recall, precision and F1 at each threshold on out-of-fold training predictions. The dashed line is the chosen threshold.", choosing_threshold, None),
    "ROC and PR curves": ("Ranking quality of the final model on the 20,000 test rows. ROC-AUC about 0.74. Grey dashed lines show a model with no skill.", roc_and_pr, None),
    "Confusion matrices": ("Test-row outcomes at the chosen and at the default threshold.", confusion_matrices, None),
    "Churn by score group": ("Observed churn in ten equal groups of test customers ordered by score. The dashed line is the overall churn rate of 5%.", score_groups, None),
    "Feature importance": ("Left: the model's coefficients. Right: how much PR-AUC drops when a feature is shuffled.", feature_importance, None),
    "Risk bands": ("Observed churn by score range, and by Low, Medium and High band. The dashed line is the overall churn rate of 5%.", risk_bands, None),
}


def build_chart(title, ctx, feature=None):
    """The list of Altair charts for one entry of CHARTS."""
    caption, builder, options = CHARTS[title]
    if options and feature not in options:
        feature = options[0]
    return builder(ctx, feature)
