"""Phase 3 tests: closed forms vs Monte Carlo, estimator recovery on simulated data, no look-ahead."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from scipy import integrate, stats

from risk1.garch import (backcast, conditional_variance, conditional_vol, fit_garch_t, garch_var_es,
                         simulate_garch_t, std_t_var_es)
from risk1.regimes import fit_ms, mixture_var_es, regime_var_es, simulate_ms
from risk1.var_es import (gaussian_closed_form, gaussian_mc, historical, student_t_closed_form,
                          student_t_mc, tail_measures)

ROOT = Path(__file__).resolve().parents[1]


# ---------- VaR / ES engine ----------
def test_historical_worked_example():
    # losses 1..100 (%): 99% VaR = L_(ceil(99)) = 99; ES = mean(99, 100) = 99.5
    r = -np.arange(1, 101) / 100
    out = historical(r, 0.99)
    assert np.isclose(out["var_log"], 0.99) and np.isclose(out["es_log"], 0.995) and out["n_tail"] == 2


def test_simple_loss_conversion():
    out = tail_measures(-np.linspace(0, 0.2, 1000), 0.99)
    assert np.isclose(out["var_simple"], 1 - np.exp(-out["var_log"]))
    assert out["es_simple"] < out["es_log"]           # 1 - e^-v < v for v > 0


def test_gaussian_closed_form_known_values():
    cf = gaussian_closed_form(0.0, 0.01, 0.99)          # z = 2.326348, phi(z)/0.01 = 2.665214
    assert np.isclose(cf["var_log"], 0.02326348, atol=1e-7) and np.isclose(cf["es_log"], 0.02665214, atol=1e-7)


def test_student_t_es_closed_form_matches_integral():
    df, a = 4.0, 0.99
    q = stats.t.ppf(a, df)
    num, _ = integrate.quad(lambda x: x * stats.t.pdf(x, df), q, np.inf)
    assert np.isclose(student_t_closed_form(df, 0, 1, a)["es_log"], num / (1 - a), rtol=1e-8)


def test_mc_methods_near_closed_form():
    rng = np.random.default_rng(42)
    r = rng.standard_t(5, 3000) * 0.01
    g, t = gaussian_mc(r, 0.99), student_t_mc(r, 0.99)
    assert abs(g["var_log"] / g["var_log_closed"] - 1) < 0.05
    assert abs(t["var_log"] / t["var_log_closed"] - 1) < 0.08


def test_mc_is_reproducible():
    r = np.random.default_rng(0).normal(0, 0.01, 500)
    assert gaussian_mc(r, 0.95) == gaussian_mc(r, 0.95)


def test_bad_inputs_raise():
    with pytest.raises(ValueError):
        historical(np.zeros(10), 0.99)
    with pytest.raises(ValueError):
        historical(np.zeros(100), 0.3)


# ---------- GARCH ----------
TRUE = dict(mu=0.05, omega=0.02, alpha=0.08, beta=0.90, nu=6.0)


def test_garch_recovers_parameters():
    f = fit_garch_t(simulate_garch_t(20000, **TRUE, seed=3) / 100)
    for k, tol in (("alpha", 0.02), ("beta", 0.02), ("nu", 1.0), ("omega", 0.008)):
        assert abs(getattr(f, k) - TRUE[k]) < tol, (k, getattr(f, k))
    assert f.converged and abs(f.persistence - 0.98) < 0.01


def test_garch_filter_matches_loop():
    rng = np.random.default_rng(42)
    e = rng.normal(size=300)
    s2 = conditional_variance(e, 0.05, 0.1, 0.85, 1.0)
    ref, prev_s, prev_e = [], 1.0, 1.0
    for t in range(301):
        prev_s = 0.05 + 0.1 * prev_e + 0.85 * prev_s
        ref.append(prev_s)
        prev_e = e[t] ** 2 if t < 300 else np.nan
    np.testing.assert_allclose(s2, ref, rtol=1e-12)


def test_garch_no_lookahead():
    x = simulate_garch_t(1500, **TRUE, seed=5) / 100
    f = fit_garch_t(x, compute_se=False)
    s1 = conditional_vol(f, x)
    x2 = x.copy(); x2[1000] = 0.3
    s2 = conditional_vol(f, x2)
    # backcast uses the first 75 obs only, so the shock at 1000 cannot move sigma_t for t <= 1000
    np.testing.assert_allclose(s1[:1001], s2[:1001])
    assert s2[1001] > s1[1001]


def test_half_life_formula():
    f = fit_garch_t(simulate_garch_t(5000, **TRUE, seed=4) / 100, compute_se=False)
    assert np.isclose(f.persistence ** f.half_life_days, 0.5)


def test_std_t_var_es_unit_variance():
    q, es = std_t_var_es(1e6, 0.99)            # nu -> inf: standard normal
    assert np.isclose(q, 2.326348, atol=1e-4) and np.isclose(es, 2.665214, atol=1e-4)


def test_garch_simple_es_by_quadrature_vs_mc():
    f = fit_garch_t(simulate_garch_t(3000, **TRUE, seed=6) / 100, compute_se=False)
    out = garch_var_es(f, 0.02, 0.99)
    c = np.sqrt((f.nu - 2) / f.nu)
    r = f.mu / 100 + 0.02 * c * np.random.default_rng(42).standard_t(f.nu, 2_000_000)
    mc = tail_measures(r, 0.99)
    assert np.isclose(out["var_log"], mc["var_log"], rtol=0.01)
    assert np.isclose(out["es_simple"], mc["es_simple"], rtol=0.01)


# ---------- Markov switching ----------
P_TRUE = np.array([[0.98, 0.02], [0.06, 0.94]])


def test_ms_recovers_parameters():
    r, s = simulate_ms(5000, [0.0008, -0.001], [0.008, 0.022], P_TRUE)
    m = fit_ms(r)
    np.testing.assert_allclose(m.sigma, [0.008, 0.022], rtol=0.06)
    np.testing.assert_allclose(np.diag(m.P), [0.98, 0.94], atol=0.02)
    assert ((m.smoothed[:, 1] > 0.5) == s).mean() > 0.9
    assert m.sigma[0] < m.sigma[1]                       # state 0 = low vol by construction


def test_ms_filtered_is_real_time():
    r, _ = simulate_ms(1500, [0, 0], [0.008, 0.022], P_TRUE)
    m = fit_ms(r)
    from risk1.regimes import hamilton_filter
    r2 = r.copy(); r2[1000] = -0.2
    f1, _, _ = hamilton_filter(r, m.mu, m.sigma, m.P, m.pi0)
    f2, _, _ = hamilton_filter(r2, m.mu, m.sigma, m.P, m.pi0)
    np.testing.assert_allclose(f1[:1000], f2[:1000])


def test_mixture_var_es_exact_vs_large_mc():
    w, mu, sd = np.array([0.7, 0.3]), np.array([0.0005, -0.001]), np.array([0.008, 0.025])
    ex = mixture_var_es(w, mu, sd, 0.99)
    rng = np.random.default_rng(1)
    k = rng.choice(2, 2_000_000, p=w)
    mc = tail_measures(rng.normal(mu[k], sd[k]), 0.99)
    assert np.isclose(ex["var_log"], mc["var_log"], rtol=0.01)
    assert np.isclose(ex["es_log"], mc["es_log"], rtol=0.01)
    assert np.isclose(ex["es_simple"], mc["es_simple"], rtol=0.01)


def test_mixture_reduces_to_single_regime():
    ex = mixture_var_es([1.0, 0.0], [0.0, 0.0], [0.01, 0.03], 0.99)
    single = regime_var_es(0.0, 0.01, 0.99)
    assert np.isclose(ex["var_log"], single["var_log"]) and np.isclose(ex["es_log"], single["es_log"])


# ---------- pipeline ----------
@pytest.mark.skipif(not (ROOT / "data" / "risk.db").exists(), reason="run `make data` first")
def test_models_pipeline(tmp_path):
    from risk1.models import main
    assert main(["--out", str(tmp_path)]) == 0
    s = json.loads((tmp_path / "summary.json").read_text())
    assert s["garch"]["converged"] and 0.9 < s["garch"]["persistence"] < 1
    assert s["regimes"]["vol_ann"][1] > s["regimes"]["vol_ann"][0]
    for d in s["var_es"]:
        assert 0 < d["var_log"] < d["es_log"]          # positive losses, ES >= VaR
    assert len(s["figures"]) == 4
