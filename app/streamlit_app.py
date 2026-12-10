"""Streamlit app: score a savings-account customer for 90-day churn risk.

Run from the project root:  streamlit run app/streamlit_app.py
The app only loads the saved model and result files (no training, no database).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from src import app_logic as al
from src.app_charts import CHARTS, build_chart, permutation_chart
from src.predict import BAND_ORDER, load_artifacts, predict_one

st.set_page_config(page_title="Savings account churn risk", page_icon=None, layout="wide")


@st.cache_resource
def get_artifacts():
    """Load the saved model once and reuse it."""
    return load_artifacts()


@st.cache_data
def get_results():
    """Load the saved result files once and reuse them."""
    return al.load_results()


try:
    model, cutoffs, means = get_artifacts()
    results = get_results()
except FileNotFoundError as err:
    st.error(str(err))
    st.stop()

observed = results["observed"]
BAND_STYLE = {"Low": st.success, "Medium": st.warning, "High": st.error}

st.title("Savings account churn risk")
st.caption("Will this customer leave within 90 days? A Logistic Regression model trained on a course dataset of 100,000 savings-account customers "
           "(5% churn). It ranks customers by risk; it is not a precise predictor.")

tab_score, tab_threshold, tab_charts, tab_insights = st.tabs(["Score a customer", "Threshold trade-off", "Charts", "Insights"])

# ---------------------------------------------------------------- 1. score one customer
with tab_score:
    form, result_col = st.columns([3, 2], gap="large")
    values = {}
    with form, st.form("customer_form"):
        st.subheader("Customer details")
        st.caption("The form starts with a typical customer. Change any values, then click **Score customer**.")
        left, right = st.columns(2)
        number_names = list(al.NUMBER_INPUTS)
        for i, name in enumerate(number_names):
            label, lo, hi, default, step, help_text = al.NUMBER_INPUTS[name]
            with (left if i % 2 == 0 else right):
                values[name] = st.number_input(label, min_value=lo, max_value=hi, value=default, step=step, help=help_text or None, key=name)
        for name, (label, default) in al.BINARY_INPUTS.items():
            values[name] = int(st.checkbox(label, value=bool(default), key=name))
        for i, (name, (label, options, default)) in enumerate(al.CATEGORY_INPUTS.items()):
            with (left if i % 2 == 0 else right):
                values[name] = st.selectbox(label, options, index=options.index(default), key=name)
        st.form_submit_button("Score customer", type="primary")  # inside a form the values above only update when this is clicked

    result = predict_one(al.build_record(values), model, cutoffs, means)
    with result_col:
        st.subheader("Result")
        band = result["risk_band"]
        BAND_STYLE[band](f"**{band} risk**")
        st.metric("Risk score: model churn probability (0 to 1)", f"{result['churn_probability']:.4f}")
        st.progress(min(max(result["churn_probability"], 0.0), 1.0))
        st.caption(f"Bands: Low below {cutoffs['medium']:g}, Medium from {cutoffs['medium']:g} up to {cutoffs['high']:g}, High at {cutoffs['high']:g} and above. "
                   "This is the model's churn-probability output. Because churners are weighted up during training, it runs high "
                   "(average 0.42 in the data against 5% real churn), so use it to **rank** customers; the observed churn rate of the band below is the realistic figure.")
        st.write(al.band_message(band, observed))
        drivers = al.driver_labels(result["top_drivers"])
        st.markdown("**What pushes this score up compared with an average customer**")
        if drivers:
            st.markdown("\n".join(f"{i}. {d}" for i, d in enumerate(drivers, 1)))
        else:
            st.write("Nothing stands out.")
        st.caption("This explains the model's score. It does not show what caused anyone to leave.")

# ---------------------------------------------------------------- 2. threshold trade-off
with tab_threshold:
    st.subheader("How many customers to flag?")
    st.write("Flagging customers costs a retention contact each; missing a churner costs a lost customer. "
             "The model's default threshold was chosen to maximise F1 because no real costs were given. "
             "Move the slider to see the trade-off for 10,000 customers.")
    table = results["threshold_table"]
    saved = results["threshold"]
    thr = st.slider("Flag customers whose score is at least", float(table["threshold"].min()), float(table["threshold"].max()),
                    float(round(saved, 2)), 0.01)
    row = al.threshold_row(table, thr)
    n = al.per_10k(row)
    c1, c2, c3 = st.columns(3)
    c1.metric("Customers flagged", f"{n['flagged']:,}", f"{row['flagged_share']:.1%} of customers", delta_color="off")
    c2.metric("Churners caught", f"{n['churners_caught']:,} of {n['churners']:,}", f"recall {row['recall']:.0%}", delta_color="off")
    c3.metric("Flagged who would churn", f"{n['flagged_who_would_churn']:,} of {n['flagged']:,}", f"precision {row['precision']:.0%}", delta_color="off")
    st.write(f"This customer (score {result['churn_probability']:.4f}) would be **{'flagged' if result['churn_probability'] >= thr else 'not flagged'}** at this threshold.")
    st.line_chart(table.set_index("threshold")[["recall", "precision", "flagged_share"]], height=300)
    st.caption("Figures come from out-of-fold predictions on the 80,000 training customers (the test rows were used once, in Insights). "
               "Per-10,000 counts assume the 5% churn rate of the dataset. Lower thresholds catch more churners but contact many more customers.")

# ---------------------------------------------------------------- 3. charts
with tab_charts:
    st.caption("Interactive charts: hover over a bar, point or cell to see its exact values.")
    choice = st.selectbox("Chart", list(CHARTS))
    caption, _, options = CHARTS[choice]
    feature = st.selectbox("Feature", options) if options else None
    try:
        panels = build_chart(choice, results, feature)
    except FileNotFoundError:
        st.info("Chart data not found. Run `python -m src.chart_data` to create it.")
    else:
        for column, panel in zip(st.columns(len(panels)), panels):
            column.altair_chart(panel, width="stretch")
        st.caption(caption)

# ---------------------------------------------------------------- 4. insights
with tab_insights:
    test = results["test"]
    m, ci = test["at_chosen_threshold"], test["bootstrap_95_ci_at_chosen_threshold"]
    st.subheader("How good is the model? (20,000 test customers, scored once)")
    rows = [(label, m[k], f"{ci[k][0]:.3f} to {ci[k][1]:.3f}") for label, k in
            [("Accuracy", "accuracy"), ("Precision", "precision"), ("Recall", "recall"), ("F1", "f1"), ("ROC-AUC", "roc_auc"), ("PR-AUC", "pr_auc")]]
    st.dataframe(pd.DataFrame(rows, columns=["Metric", f"At threshold {test['threshold']:.4f}", "95% interval"]).style.format({f"At threshold {test['threshold']:.4f}": "{:.3f}"}),
                 hide_index=True)
    st.write("Accuracy looks high only because 95% of customers do not churn. The model ranks churners clearly better than chance "
             "but is not precise: most flagged customers would not have churned, and most churners are not flagged.")

    st.subheader("Observed churn by risk band (all 100,000 customers)")
    band_rows = []
    for b in reversed(BAND_ORDER):
        s = results["summary"]["all_customers"][b]
        band_rows.append((b, s["customers"], s["share_of_customers"], s["observed_churn_rate"], s["share_of_all_churners"]))
    st.dataframe(pd.DataFrame(band_rows, columns=["Band", "Customers", "Share of customers", "Observed churn", "Share of all churners"]).style.format(
        {"Customers": "{:,}", "Share of customers": "{:.1%}", "Observed churn": "{:.1%}", "Share of all churners": "{:.1%}"}), hide_index=True)
    st.caption("Low is less likely to churn, not safe: it still holds a large share of all churners because it is most of the customers.")

    st.subheader("What drives the score")
    st.altair_chart(permutation_chart(results, top=6).properties(height=240), width="stretch")
    st.caption("Drop in PR-AUC on the test rows when one input is shuffled (hover a bar for the exact value). Age, income, balance, spend, transactions and region add almost nothing.")

    st.subheader("Suggestions")
    st.markdown(
        "- **Look at payment failures first**: failed payments are the strongest signal, and failed payments are something the bank can reduce.\n"
        "- **Answer support tickets quickly**: more tickets goes with higher risk.\n"
        "- **Welcome new accounts**: shorter tenure goes with higher risk, so the first months matter.\n"
        "- **Encourage auto-save**: customers with auto-save on churn less. This is worth testing, not assuming.\n"
        "- **Use the score to prioritise**: contact the High band first with personal outreach, and use low-cost nudges for Medium.")
    st.caption("These are recommendations from associations in the data (my reading, not tested). The data cannot show that any action reduces churn, "
               "and when `days_since_last_login` was measured relative to the 90-day window is unconfirmed.")

st.divider()
st.caption("Educational project built on a course dataset. Not for real lending, pricing or account decisions.")
