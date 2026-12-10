from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.app_logic import load_results
from src.predict import load_artifacts

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")

try:
    load_artifacts()
    load_results()
    HAVE_ARTIFACTS = True
except FileNotFoundError:
    HAVE_ARTIFACTS = False

pytestmark = pytest.mark.skipif(not HAVE_ARTIFACTS, reason="saved model and result files not found")


def run_app():
    return AppTest.from_file(APP, default_timeout=60).run()


def test_app_starts_without_errors_and_shows_a_score():
    at = run_app()
    assert not at.exception
    assert [t.label for t in at.tabs] == ["Score a customer", "Threshold trade-off", "Charts", "Insights"]
    score = next(m for m in at.metric if m.label.startswith("Risk score"))
    assert 0.0 <= float(score.value) <= 1.0
    assert [s.value for s in at.success] == ["**Low risk**"]  # the starting 'typical customer'


def test_risky_customer_gets_high_band_and_drivers():
    at = run_app()
    for key, value in {"failed_payments_6m": 5, "support_tickets_6m": 4, "account_tenure_months": 3}.items():
        at.number_input(key=key).set_value(value)
    at.checkbox(key="auto_save_enabled").uncheck()
    at.button[0].click()  # the "Score customer" button
    at = at.run()
    assert [e.value for e in at.error] == ["**High risk**"]
    assert any("Failed payments" in m.value for m in at.markdown)


def test_score_button_exists_and_clicking_it_rescores():
    at = run_app()
    assert [b.label for b in at.button] == ["Score customer"]
    before = next(m for m in at.metric if m.label.startswith("Risk score")).value
    at.number_input(key="failed_payments_6m").set_value(5)
    at.button[0].click()  # edit and click in the same run, as a form submit does in the browser
    at = at.run()
    assert next(m for m in at.metric if m.label.startswith("Risk score")).value != before


def test_threshold_slider_changes_the_flagged_count():
    at = run_app()
    flagged_default = next(m for m in at.metric if m.label == "Customers flagged").value
    at.slider[0].set_value(0.5)
    at = at.run()
    flagged_low = next(m for m in at.metric if m.label == "Customers flagged").value
    assert int(flagged_low.replace(",", "")) > int(flagged_default.replace(",", ""))
