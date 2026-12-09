import numpy as np
import pandas as pd

from src.config import TARGET
from src.stats_tests import (
    chi_square_test,
    cramers_v,
    label_effect,
    leakage_screen,
    mann_whitney_test,
    run_all_tests,
)


def synthetic(n=4000, seed=1):
    rng = np.random.default_rng(seed)
    y = rng.binomial(1, 0.2, n)
    return pd.DataFrame(
        {
            TARGET: y,
            "signal_num": rng.normal(0, 1, n) + 1.5 * y,      # clearly higher for churners
            "noise_num": rng.normal(0, 1, n),                   # unrelated
            "signal_cat": np.where(rng.random(n) < 0.1 + 0.5 * y, "A", "B"),
            "noise_cat": rng.choice(["x", "y", "z"], n),
        }
    )


def test_mann_whitney_detects_signal_and_ignores_noise():
    df = synthetic()
    sig, noise = mann_whitney_test(df, "signal_num"), mann_whitney_test(df, "noise_num")
    assert sig["effect_size"] > 0.8 and sig["p_value"] < 1e-10
    assert abs(noise["effect_size"] - 0.5) < 0.05 and noise["p_value"] > 0.001


def test_chi_square_detects_signal_and_ignores_noise():
    df = synthetic()
    sig, noise = chi_square_test(df, "signal_cat"), chi_square_test(df, "noise_cat")
    assert sig["effect_size"] > 0.3 and sig["p_value"] < 1e-10
    assert noise["effect_size"] < 0.1


def test_cramers_v_is_between_0_and_1():
    assert cramers_v(0.0, 100, (2, 2)) == 0.0
    assert abs(cramers_v(100.0, 100, (2, 2)) - 1.0) < 1e-12


def test_run_all_tests_table_and_bonferroni():
    df = synthetic()
    res = run_all_tests(df, categorical=["signal_cat", "noise_cat"], numeric=["signal_num", "noise_num"], binary=[])
    assert len(res) == 4
    assert res.iloc[0]["feature"] in {"signal_num", "signal_cat"}          # strongest effect first
    assert (res["p_bonferroni"] >= res["p_value"]).all()
    assert res.set_index("feature").loc["signal_num", "significant"]


def test_leakage_screen_flags_near_perfect_feature():
    df = synthetic()
    df["leaky"] = df[TARGET] * 10 + np.random.default_rng(2).normal(0, 0.1, len(df))
    res = run_all_tests(df, categorical=[], numeric=["leaky", "noise_num"], binary=[])
    assert leakage_screen(res) == ["leaky"]


def test_label_effect_levels():
    assert label_effect("AUC", 0.51) == "negligible"
    assert label_effect("AUC", 0.60) == "small"
    assert label_effect("AUC", 0.95) == "large"
    assert label_effect("Cramer's V", 0.05) == "negligible"
