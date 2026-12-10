"""Dashboard data layer tests (the Streamlit UI itself needs streamlit installed)."""
from __future__ import annotations

import py_compile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from risk1.dashboard_data import (DashboardDataError, exceptions_frame, garch_decay_path, inr_table,
                                  kupiec_explain, limit_what_if, load_dashboard_data, regime_what_if, tail_frequency)
from risk1.models import METHOD_LABELS

ROOT = Path(__file__).resolve().parents[1]


def test_app_compiles():
    py_compile.compile(str(ROOT / "app" / "streamlit_app.py"), doraise=True)


def test_missing_outputs_raise(tmp_path):
    with pytest.raises(DashboardDataError):
        load_dashboard_data(tmp_path)


def test_inr_table_scales_simple_loss():
    ve = pd.DataFrame([{"method": "historical", "type": "unconditional", "conf": 0.99,
                        "var_simple": 0.0359, "es_simple": 0.0584}])
    t = inr_table(ve, 10_000_000, 0.99, METHOD_LABELS)
    assert t["VaR (INR)"].iloc[0] == 359_000 and t["ES (INR)"].iloc[0] == 584_000
    with pytest.raises(ValueError):
        inr_table(ve, -1, 0.99, METHOD_LABELS)


def test_exceptions_frame():
    bt = pd.DataFrame({"loss": [0.01, 0.05], "garch_t_var99": [0.03, 0.03], "garch_t_es99": [0.04, 0.04]})
    ex = exceptions_frame(bt, "garch_t", 0.99)
    assert ex["exception"].tolist() == [False, True] and np.isclose(ex["var_pct"].iloc[0], 3.0)
    with pytest.raises(KeyError):
        exceptions_frame(bt, "nope", 0.99)


@pytest.mark.skipif(not all((ROOT / "reports" / p).exists() for p in (
    "backtest/summary.json", "backtest/backtest_daily.csv", "models/summary.json", "models/conditional_series.csv",
    "eda/summary.json", "eda/rolling_vol_NSEBANK.csv", "limits/summary.json")), reason="run make run first")
def test_load_real_outputs():
    d = load_dashboard_data(ROOT / "reports")
    assert d["recommended"] in METHOD_LABELS and len(d["backtest"]) > 1000


def test_garch_decay_path_formula():
    g = {"alpha": 0.1, "beta": 0.88, "uncond_vol_ann": 0.20}
    p = garch_decay_path(g, 0.30, horizon=60)
    assert np.isclose(p["expected_vol_ann_pct"].iloc[0], 30.0)                  # day 1 = tomorrow's vol
    h = 40
    expected = np.sqrt(0.2 ** 2 + 0.98 ** (h - 1) * (0.3 ** 2 - 0.2 ** 2)) * 100
    assert np.isclose(p["expected_vol_ann_pct"].iloc[h - 1], expected)
    assert (np.diff(p["expected_vol_ann_pct"]) < 0).all()                       # decays toward long run
    with pytest.raises(ValueError):
        garch_decay_path(g, 0.3, horizon=0)


def test_regime_what_if_extremes():
    rg = {"mu_daily": [0.0005, -0.001], "sigma_daily": [0.008, 0.025]}
    calm, stress = regime_what_if(rg, 0.0, 0.99), regime_what_if(rg, 1.0, 0.99)
    from scipy import stats
    assert np.isclose(calm["var_log"], -0.0005 + 0.008 * stats.norm.ppf(0.99))
    assert stress["var_log"] > calm["var_log"]
    with pytest.raises(ValueError):
        regime_what_if(rg, 1.5, 0.99)


def test_kupiec_explain_and_tail_frequency():
    k = kupiec_explain(10, 250, 0.99)
    assert k["verdict"] == "rejected" and k["zone_if_250"] == "red"
    assert kupiec_explain(5, 1000, 0.99)["zone_if_250"] is None
    r = pd.Series(np.random.default_rng(42).normal(0, 0.01, 200_000))
    tf = tail_frequency(r, (2, 3))
    assert abs(tf["Ratio"].iloc[0] - 1) < 0.05                                 # normal data -> ratio ~ 1


def test_limit_what_if_validates_inputs():
    bt = pd.DataFrame({"loss": np.r_[np.full(985, 0.005), np.linspace(0.031, 0.05, 15)],
                       "garch_t_var99": np.full(1000, 0.03)})
    w = limit_what_if(bt, "garch_t", 0.02)
    assert w["exceptions_at_k"] <= 10 and w["k"] == w["k_auto"]
    assert limit_what_if(bt, "garch_t", 0.02, k=1.0)["exceptions_at_k"] == 15
    with pytest.raises(ValueError):
        limit_what_if(bt, "garch_t", 0.02, pctl=10)


@pytest.mark.skipif(not (ROOT / "reports" / "limits" / "summary.json").exists(), reason="run make run first")
def test_limit_what_if_reproduces_official_limit():
    import json
    d = load_dashboard_data(ROOT / "reports")
    lim = json.loads((ROOT / "reports" / "limits" / "summary.json").read_text())
    w = limit_what_if(d["backtest"], lim["method"], lim["current_var_log"])
    assert w["limit"] == lim["limit_simple"] and np.isclose(w["utilisation"], lim["utilisation"])
