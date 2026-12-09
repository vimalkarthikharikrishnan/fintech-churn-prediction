import pandas as pd
import pytest

from src import app_logic as al
from src.features import FEATURES


def test_default_record_has_exactly_the_model_inputs_in_order():
    record = al.default_record()
    assert list(record) == FEATURES
    for name, (_, lo, hi, default, _, _) in al.NUMBER_INPUTS.items():
        assert lo <= default <= hi, name
    for name, (_, options, default) in al.CATEGORY_INPUTS.items():
        assert default in options, name


def test_input_definitions_cover_all_features():
    assert set(al.NUMBER_INPUTS) | set(al.BINARY_INPUTS) | set(al.CATEGORY_INPUTS) == set(FEATURES)
    assert set(al.DRIVER_LABELS) == set(FEATURES)


def test_build_record_rejects_missing_and_extra_inputs():
    record = al.default_record()
    with pytest.raises(ValueError):
        al.build_record({k: v for k, v in record.items() if k != "age"})
    with pytest.raises(ValueError):
        al.build_record({**record, "churn_90d": 1})


def test_driver_labels():
    assert al.driver_labels("failed_payments_6m, auto_save_enabled") == ["Failed payments", "Auto-save setting"]
    assert al.driver_labels("none") == []
    assert al.driver_labels("brand_new_feature") == ["Brand new feature"]


def test_band_message_quotes_the_group_rate_not_a_probability():
    msg = al.band_message("High", {"Low": 0.026, "Medium": 0.073, "High": 0.216})
    assert "21.6%" in msg and "4.3 times" in msg and "not a probability" in msg


def test_threshold_row_and_per_10k():
    table = pd.DataFrame({"threshold": [0.5, 0.6, 0.7], "precision": [0.1, 0.2, 0.3], "recall": [0.6, 0.4, 0.2], "flagged_share": [0.3, 0.1, 0.03]})
    row = al.threshold_row(table, 0.58)
    assert row["threshold"] == 0.6
    n = al.per_10k(row)
    assert n == {"customers": 10000, "churners": 500, "flagged": 1000, "churners_caught": 200, "flagged_who_would_churn": 200, "churners_missed": 300}


def test_figures_listed_in_the_app_exist():
    missing = [f for f, _, _ in al.FIGURES if not (al.FIGURES_DIR / f).exists()]
    assert not missing, missing
