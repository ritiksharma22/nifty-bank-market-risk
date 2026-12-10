"""Drive the whole Streamlit app with a fake `streamlit`/`altair` across many widget combinations.

Verifies every code path of app/streamlit_app.py runs without Python errors on the real outputs, that no
chart builder fails (a failure would surface as a warning), and that key numbers shown equal the pipeline's.
Real Streamlit/Altair rendering is not tested here.
"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

import pytest

from tests.fake_streamlit import Anything, FakeStreamlit

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app" / "streamlit_app.py"
NEEDED = ["models/summary.json", "models/conditional_series.csv", "backtest/summary.json",
          "backtest/backtest_daily.csv", "eda/summary.json", "eda/rolling_vol_NSEBANK.csv", "limits/summary.json"]
HAVE = all((ROOT / "reports" / p).exists() for p in NEEDED)


def run_app(monkeypatch, overrides=None) -> FakeStreamlit:
    fake = FakeStreamlit(overrides)
    monkeypatch.setitem(sys.modules, "streamlit", fake)
    monkeypatch.setitem(sys.modules, "altair", Anything())
    sys.modules.pop("risk1.dashboard_charts", None)        # re-import against the fake altair
    runpy.run_path(str(APP), run_name="__main__")
    return fake


SCENARIOS = [
    {},
    {"Confidence level": 0.95, "Model to inspect": "historical"},
    {"Model to inspect": "gaussian_mc", "Window": "63 days (about 3 months)", "Probability type": "Both"},
    {"Model to inspect": "student_t_mc", "Show explanations": False, "Automatic k": False, "k": 1.4},
    {"Model to inspect": "ms_mixture", "Confidence level": 0.95, "Probability type": "Filtered (real time)",
     "Series": ["NSEBANK"], "Search a term": "kupiec"},
    {"Series": [], "Exceptions (x)": 0, "VaR level": 0.95, "Limit percentile": 99, "Early-warning level": 0.5},
    {"Exceptions (x)": 300, "Days tested (N)": 250},          # invalid input -> handled error message
    {"Portfolio value (INR)": 0.0, "Scale tomorrow's volatility by": 4.0, "Days ahead": 250,
     "Probability that tomorrow is a stressed day": 1.0},
]


@pytest.mark.skipif(not HAVE, reason="run `make run` first")
@pytest.mark.parametrize("overrides", SCENARIOS)
def test_app_runs_every_path(monkeypatch, overrides):
    fake = run_app(monkeypatch, overrides)
    assert fake.warnings == [], fake.warnings                  # no chart builder failed
    charts = [c for c in fake.calls if c[0] == "altair_chart"]
    assert len(charts) >= 14 or overrides.get("Series") == []
    if overrides.get("Exceptions (x)") == 300:
        assert fake.errors == ["Exceptions cannot exceed the number of days."]
    else:
        assert fake.errors == []


@pytest.mark.skipif(not HAVE, reason="run `make run` first")
def test_app_numbers_match_pipeline(monkeypatch):
    import json
    lim = json.loads((ROOT / "reports" / "limits" / "summary.json").read_text())
    fake = run_app(monkeypatch, {"Portfolio value (INR)": 10_000_000.0})
    metrics = {c[1][0]: (c[1][1], c[1][2]) for c in fake.calls if c[0] == "metric"}
    assert metrics["Daily VaR limit"][0] == f"₹{lim['limit_simple'] * 1e7:,.0f}"
    assert metrics["Limit utilisation"][0] == f"{lim['utilisation'] * 100:.0f}%"
    assert metrics["Limit utilisation"][1] == lim["status"]
    # the what-if with default settings must reproduce the official limit
    assert metrics["Limit"][0] == f"₹{lim['limit_simple'] * 1e7:,.0f}"
    assert metrics["Exceptions at this k"][0] == lim["calibration"]["exceptions_at_k"]
