"""One-day VaR and Expected Shortfall: historical, Gaussian and Student-t (Monte Carlo + closed form).

Conventions
-----------
* Input: daily LOG returns r. Log loss L = -r. VaR and ES are POSITIVE loss magnitudes.
* VaR_a = a-quantile of L.  ES_a = E[L | L >= VaR_a].
* Simple (percentage-of-value) loss from a log loss v is 1 - exp(-v). Because the map is
  monotone, VaR_simple = 1 - exp(-VaR_log) exactly; ES_simple is the tail mean of simple
  losses (NOT 1 - exp(-ES_log), which would understate it slightly by Jensen's inequality).
* Monte Carlo: N_MC_PATHS draws from np.random.default_rng(SEED), one fresh generator per call,
  so every number is reproducible and independent of call order.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from risk1.config import CONF_LEVELS, N_MC_PATHS, SEED
from risk1.stats_tools import robust_t_fit


def _check(r, alpha: float) -> np.ndarray:
    a = np.asarray(r, dtype=float)
    if a.ndim != 1 or a.size < 30:
        raise ValueError(f"need a 1-D sample of >= 30 returns, got shape {a.shape}")
    if not np.isfinite(a).all():
        raise ValueError("returns contain NaN/inf")
    if not 0.5 < alpha < 1:
        raise ValueError(f"confidence level must be in (0.5, 1), got {alpha}")
    return a


def tail_measures(log_returns: np.ndarray, alpha: float) -> dict[str, float]:
    """VaR/ES from a sample (empirical or simulated) of log returns.

    VaR uses the inverted-CDF order statistic L_(ceil(n*alpha)) - no interpolation, so it is
    always an observed loss. ES averages all losses >= VaR.
    """
    a = _check(log_returns, alpha)
    loss = -a
    var = float(np.quantile(loss, alpha, method="inverted_cdf"))
    tail = loss[loss >= var]
    return {"var_log": var, "es_log": float(tail.mean()),
            "var_simple": float(1 - np.exp(-var)), "es_simple": float((1 - np.exp(-tail)).mean()),
            "n_tail": int(tail.size)}


def historical(r, alpha: float) -> dict[str, float]:
    """Historical simulation: the empirical loss distribution itself."""
    return tail_measures(_check(r, alpha), alpha)


# ---------- Gaussian ----------
def gaussian_closed_form(mu: float, sigma: float, alpha: float) -> dict[str, float]:
    """r ~ N(mu, sigma^2):  VaR = -mu + sigma z_a ;  ES = -mu + sigma * phi(z_a) / (1 - a)."""
    z = stats.norm.ppf(alpha)
    return {"var_log": -mu + sigma * z, "es_log": -mu + sigma * stats.norm.pdf(z) / (1 - alpha)}


def gaussian_mc(r, alpha: float, n: int = N_MC_PATHS, seed: int = SEED) -> dict[str, float]:
    """Fit mean/sd, simulate n one-day log returns, measure the tail."""
    a = _check(r, alpha)
    mu, sd = float(a.mean()), float(a.std(ddof=1))
    sims = np.random.default_rng(seed).normal(mu, sd, n)
    out = tail_measures(sims, alpha)
    cf = gaussian_closed_form(mu, sd, alpha)
    out.update({"mu": mu, "sigma": sd, "var_log_closed": cf["var_log"], "es_log_closed": cf["es_log"]})
    return out


# ---------- Student-t ----------
def student_t_closed_form(df: float, loc: float, scale: float, alpha: float) -> dict[str, float]:
    """r = loc + scale * T, T ~ t(df).  With q = t_df^{-1}(a):
    VaR = -loc + scale q ;  ES = -loc + scale * f_df(q) / (1 - a) * (df + q^2) / (df - 1)   (df > 1).
    """
    if df <= 1:
        raise ValueError("ES of a Student-t needs df > 1")
    q = stats.t.ppf(alpha, df)
    es_std = stats.t.pdf(q, df) / (1 - alpha) * (df + q * q) / (df - 1)
    return {"var_log": -loc + scale * q, "es_log": -loc + scale * es_std}


def student_t_mc(r, alpha: float, n: int = N_MC_PATHS, seed: int = SEED) -> dict[str, float]:
    """Multi-start MLE fit of a location-scale t, simulate n one-day log returns, measure the tail."""
    a = _check(r, alpha)
    df, loc, scale = robust_t_fit(a)
    sims = loc + scale * np.random.default_rng(seed).standard_t(df, n)
    out = tail_measures(sims, alpha)
    cf = student_t_closed_form(df, loc, scale, alpha)
    out.update({"df": float(df), "loc": float(loc), "scale": float(scale),
                "var_log_closed": cf["var_log"], "es_log_closed": cf["es_log"]})
    return out


def compare_methods(r, levels: list[float] = CONF_LEVELS) -> pd.DataFrame:
    """Unconditional VaR/ES table: method x confidence level."""
    rows = []
    for a in levels:
        for name, fn in (("historical", historical), ("gaussian_mc", gaussian_mc), ("student_t_mc", student_t_mc)):
            res = fn(r, a)
            rows.append({"method": name, "conf": a, **{k: res[k] for k in
                         ("var_log", "es_log", "var_simple", "es_simple", "n_tail")}})
    return pd.DataFrame(rows)
