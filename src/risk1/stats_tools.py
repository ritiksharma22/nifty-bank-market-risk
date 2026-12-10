"""Statistics toolkit used by EDA and later phases. Written out explicitly (no statsmodels)
so every formula is visible and testable.

Conventions: returns are daily log returns; volatility is annualised with sqrt(252).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from risk1.config import TRADING_DAYS


def _clean(x: pd.Series | np.ndarray, name: str = "x", min_n: int = 3) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    if a.ndim != 1:
        raise ValueError(f"{name}: expected 1-D data")
    if not np.isfinite(a).all():
        raise ValueError(f"{name}: contains NaN or inf")
    if a.size < min_n:
        raise ValueError(f"{name}: need at least {min_n} observations, got {a.size}")
    return a


def describe_returns(r: pd.Series | np.ndarray) -> dict[str, float]:
    """Moments of a return series.

    skew and excess kurtosis use the bias-corrected sample estimators (normal -> 0, 0).
    Jarque-Bera uses the population (biased) moments, as in its original definition:
    JB = n/6 * (S^2 + K^2/4), asymptotically chi2(2) under normality.
    """
    a = _clean(r, "returns", 8)
    jb = stats.jarque_bera(a)
    sd = a.std(ddof=1)
    return {
        "n": int(a.size),
        "mean_daily": float(a.mean()),
        "std_daily": float(sd),
        "ann_return_log": float(a.mean() * TRADING_DAYS),
        "ann_vol": float(sd * np.sqrt(TRADING_DAYS)),
        "skew": float(stats.skew(a, bias=False)),
        "excess_kurtosis": float(stats.kurtosis(a, fisher=True, bias=False)),
        "min": float(a.min()),
        "max": float(a.max()),
        "jb_stat": float(jb.statistic),
        "jb_pvalue": float(jb.pvalue),
    }


def acf(x: pd.Series | np.ndarray, nlags: int) -> np.ndarray:
    """Sample autocorrelation rho_0..rho_nlags.

    rho_k = sum_{t=1}^{n-k} (x_t - xbar)(x_{t+k} - xbar) / sum_{t=1}^{n} (x_t - xbar)^2
    (same estimator as statsmodels.tsa.stattools.acf with adjusted=False).
    """
    a = _clean(x, "x")
    if not 1 <= nlags < a.size:
        raise ValueError(f"nlags must be in [1, n-1]; got {nlags} for n={a.size}")
    d = a - a.mean()
    denom = float(d @ d)
    if denom == 0:
        raise ValueError("acf: series is constant")
    return np.array([1.0] + [float(d[:-k] @ d[k:]) / denom for k in range(1, nlags + 1)])


def ljung_box(x: pd.Series | np.ndarray, lags: list[int]) -> pd.DataFrame:
    """Ljung-Box Q test for no autocorrelation up to lag h.

    Q(h) = n (n + 2) * sum_{k=1}^{h} rho_k^2 / (n - k),   p = P[chi2(h) > Q(h)].
    """
    a = _clean(x, "x")
    h_max = max(lags)
    rho = acf(a, h_max)
    n = a.size
    rows = []
    for h in sorted(lags):
        k = np.arange(1, h + 1)
        q = n * (n + 2) * float(np.sum(rho[1:h + 1] ** 2 / (n - k)))
        rows.append({"lag": h, "Q": q, "pvalue": float(stats.chi2.sf(q, h))})
    return pd.DataFrame(rows)


def rolling_vol(r: pd.Series, window: int) -> pd.Series:
    """Annualised rolling volatility over the window ENDING at t (includes r_t).

    This is a realised (descriptive) measure. A forecast for day t must use
    ``rolling_vol(r, w).shift(1)`` so it only sees data through t-1.
    """
    if window < 2:
        raise ValueError("window must be >= 2")
    return r.rolling(window, min_periods=window).std(ddof=1) * np.sqrt(TRADING_DAYS)


def drawdown(prices: pd.Series) -> pd.Series:
    """Drawdown D_t = P_t / max_{s<=t} P_s - 1 (simple, <= 0)."""
    if (prices <= 0).any():
        raise ValueError("drawdown: prices must be positive")
    return prices / prices.cummax() - 1.0


def drawdown_episodes(prices: pd.Series, top: int = 5) -> pd.DataFrame:
    """Peak-to-trough episodes ranked by depth.

    An episode starts at a running peak, reaches its lowest drawdown (trough) and ends on the
    first day the price regains the peak (recovery). Unrecovered episodes have recovery = NaT.
    Durations are counted in trading days (rows).
    """
    p = prices.dropna()
    dd = drawdown(p).to_numpy()
    idx = p.index
    out = []
    i, n = 0, len(p)
    while i < n:
        if dd[i] < 0:
            start = i - 1                      # last peak (dd == 0) before the decline
            j = i
            while j < n and dd[j] < 0:
                j += 1
            seg = dd[i:j]
            t = i + int(np.argmin(seg))
            out.append({
                "peak_date": idx[start], "trough_date": idx[t],
                "recovery_date": idx[j] if j < n else pd.NaT,
                "depth": float(dd[t]),
                "days_peak_to_trough": t - start,
                "days_trough_to_recovery": (j - t) if j < n else np.nan,
            })
            i = j
        else:
            i += 1
    df = pd.DataFrame(out, columns=["peak_date", "trough_date", "recovery_date", "depth",
                                    "days_peak_to_trough", "days_trough_to_recovery"])
    return df.sort_values("depth").head(top).reset_index(drop=True)


def beta_and_te(r_p: pd.Series, r_b: pd.Series) -> dict[str, float]:
    """OLS beta of portfolio on benchmark, correlation, and annualised tracking error.

    beta = Cov(r_p, r_b) / Var(r_b);  TE = std(r_p - r_b) * sqrt(252). Aligned on common dates.
    """
    j = pd.concat([r_p, r_b], axis=1, join="inner").dropna()
    if len(j) < 30:
        raise ValueError("beta_and_te: fewer than 30 common observations")
    a, b = j.iloc[:, 0].to_numpy(), j.iloc[:, 1].to_numpy()
    c = np.cov(a, b, ddof=1)
    return {"n_common": int(len(j)), "beta": float(c[0, 1] / c[1, 1]),
            "correlation": float(np.corrcoef(a, b)[0, 1]),
            "tracking_error_ann": float((a - b).std(ddof=1) * np.sqrt(TRADING_DAYS))}


def fit_student_t(r: pd.Series | np.ndarray) -> dict[str, float]:
    """MLE fit of a location-scale Student-t (df, loc, scale) via scipy."""
    df, loc, scale = robust_t_fit(r)
    return {"df": float(df), "loc": float(loc), "scale": float(scale)}


def robust_t_fit(r, df_starts: tuple[float, ...] = (2.5, 4.0, 8.0, 20.0)) -> tuple[float, float, float]:
    """MLE of a location-scale Student-t, started from several df values; keeps the highest log-likelihood.

    scipy's single-start t.fit can stop at different local optima in nearly identical samples
    (seen in the backtest: df 2.3 vs 11.8 on windows one day apart), so one start is not enough.
    """
    a = _clean(r, "returns", 30)
    best, best_ll = None, -np.inf
    for d0 in df_starts:
        est = stats.t.fit(a, d0, loc=np.median(a), scale=a.std())
        ll = float(stats.t.logpdf(a, *est).sum())
        if np.isfinite(ll) and ll > best_ll:
            best, best_ll = est, ll
    if best is None:
        raise ValueError("robust_t_fit: no start produced a finite likelihood")
    return tuple(map(float, best))
