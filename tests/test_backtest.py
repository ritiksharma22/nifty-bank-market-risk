"""Phase 4 tests: Kupiec worked examples, traffic light, no look-ahead, recommendation rules."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from risk1.backtest import (evaluate, forecast_window, kupiec_pof, recommend, rolling_zone_shares,
                            run_backtest, traffic_light)


# Worked examples, N = 250, p = 0.01 (computed by hand in the docstring of kupiec_pof):
#   x=0 : LR = -2*250*ln(0.99)                                         = 5.0252, p = 0.0250
#   x=5 : LR = -2[245 ln .99 + 5 ln .01] + 2[245 ln .98 + 5 ln .02]    = 1.9568, p = 0.1619
#   x=10: LR = -2[240 ln .99 + 10 ln .01] + 2[240 ln .96 + 10 ln .04]  = 12.955, p = 0.0003
@pytest.mark.parametrize("x, lr, p", [(0, 5.0252, 0.0250), (5, 1.9568, 0.1619), (10, 12.955, 0.000319)])
def test_kupiec_worked_examples(x, lr, p):
    k = kupiec_pof(x, 250, 0.01)
    assert np.isclose(k["LR"], lr, atol=5e-4) and np.isclose(k["pvalue"], p, atol=5e-4)


def test_kupiec_at_expectation_is_zero():
    k = kupiec_pof(10, 1000, 0.01)
    assert np.isclose(k["LR"], 0) and np.isclose(k["pvalue"], 1)


def test_kupiec_matches_scipy_binomial_lr():
    x, n, p = 37, 2000, 0.01
    ll0 = stats.binom.logpmf(x, n, p)
    ll1 = stats.binom.logpmf(x, n, x / n)
    assert np.isclose(kupiec_pof(x, n, p)["LR"], 2 * (ll1 - ll0))


def test_kupiec_rejects_bad_input():
    with pytest.raises(ValueError):
        kupiec_pof(5, 0, 0.01)


@pytest.mark.parametrize("x, zone", [(0, "green"), (4, "green"), (5, "yellow"), (9, "yellow"), (10, "red"), (30, "red")])
def test_traffic_light_bounds(x, zone):
    assert traffic_light(x) == zone


def test_rolling_zone_shares():
    exc = pd.Series([0] * 300)
    exc.iloc[[10, 20, 30, 40, 50]] = 1             # 5 exceptions early -> first windows yellow
    s = rolling_zone_shares(exc)
    assert s["n_windows"] == 51 and np.isclose(s["green"] + s["yellow"] + s["red"], 1)
    assert s["yellow"] > 0 and s["red"] == 0


def test_forecast_uses_only_window():
    rng = np.random.default_rng(42)
    x = rng.standard_t(5, 800) * 0.01
    r = pd.Series(x, index=pd.bdate_range("2015-01-01", periods=800))
    bt1 = run_backtest(r.iloc[:760], window=500, progress=False)
    r2 = r.copy(); r2.iloc[700] = -0.25            # change a future return
    bt2 = run_backtest(r2.iloc[:760], window=500, progress=False)
    cols = [c for c in bt1.columns if "_var" in c or "_es" in c]
    # forecasts for days up to and including 700 must not change
    pd.testing.assert_frame_equal(bt1.loc[:r.index[700], cols], bt2.loc[:r.index[700], cols])
    assert not np.allclose(bt1.loc[r.index[701]:, cols], bt2.loc[r.index[701]:, cols])


def test_forecast_window_positive_and_ordered():
    w = np.random.default_rng(1).standard_t(4, 500) * 0.012
    f = forecast_window(w, None)
    for m in ("historical", "gaussian_mc", "student_t_mc", "garch_t"):
        assert 0 < f[m][0.95][0] < f[m][0.99][0]       # 99% VaR above 95% VaR
        assert f[m][0.99][0] <= f[m][0.99][1]          # ES >= VaR


def _fake_eval(spec):
    rows = []
    for m, (z, p99, p95, green, es_ratio, mv) in spec.items():
        rows.append({"method": m, "conf": 0.99, "zone_now": z, "kupiec_p": p99, "share_green": green,
                     "share_red": 1 - green, "es_ratio": es_ratio, "mean_var": mv})
        rows.append({"method": m, "conf": 0.95, "kupiec_p": p95})
    return pd.DataFrame(rows)


def test_recommend_rules():
    ev = _fake_eval({"historical": ("green", 0.30, 0.40, 0.70, 1.10, 0.035),
                     "gaussian_mc": ("red", 0.001, 0.50, 0.40, 1.60, 0.030),
                     "garch_t": ("green", 0.40, 0.20, 0.705, 1.02, 0.032),
                     "ms_mixture": ("yellow", 0.20, 0.01, 0.90, 1.00, 0.025)})
    rec = recommend(ev)
    assert rec["method"] == "garch_t" and not rec["fallback"]          # tie on green -> ES ratio closest to 1
    assert rec["rules"][0]["dropped"] == ["gaussian_mc"]
    assert rec["rules"][2]["dropped"] == ["ms_mixture"]
    assert "not investment advice" in rec["label"]


def test_recommend_fallback():
    ev = _fake_eval({"a": ("red", 0.5, 0.5, 0.3, 1, 0.03), "b": ("red", 0.5, 0.5, 0.6, 1, 0.03)})
    rec = recommend(ev)
    assert rec["fallback"] and rec["method"] == "b" and "add-on" in rec["note"]


def test_fallback_keeps_r1():
    # all fail Kupiec; 'a' is red now but has the most green windows -> must not be chosen
    ev = _fake_eval({"a": ("red", 0.01, 0.5, 0.9, 1, 0.03), "b": ("green", 0.01, 0.5, 0.7, 1.2, 0.03),
                     "c": ("yellow", 0.01, 0.5, 0.6, 1.0, 0.03)})
    rec = recommend(ev)
    assert rec["fallback"] and rec["method"] == "b"


def test_robust_t_fit_beats_or_matches_single_start():
    from risk1.stats_tools import robust_t_fit
    rng = np.random.default_rng(42)
    for k in range(5):
        x = rng.standard_t(8, 500) * 0.01
        single = stats.t.fit(x)
        multi = robust_t_fit(x)
        assert stats.t.logpdf(x, *multi).sum() >= stats.t.logpdf(x, *single).sum() - 1e-6
