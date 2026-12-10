"""Two-state Markov-switching model of daily returns (switching mean and variance), fitted by EM.

    r_t | s_t = k  ~  N(mu_k, sigma_k^2),   P(s_t = j | s_{t-1} = i) = P_ij
States are ordered so that state 0 is the LOW-volatility regime and state 1 the HIGH-volatility one.

E-step: Hamilton filter (forward, scaled) and Kim smoother (backward).
M-step: closed-form weighted means/variances and expected transition counts.

Two kinds of regime probability:
* filtered  P(s_t | r_1..r_t)  - real-time given the parameters
* smoothed  P(s_t | r_1..r_T)  - uses the whole sample (labels are NOT real-time)
Parameters are always full-sample estimates here; the backtest (Phase 4) re-estimates them.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize, stats

from risk1.config import N_MC_PATHS, N_REGIMES, SEED


@dataclass
class MSFit:
    mu: np.ndarray          # (K,)
    sigma: np.ndarray       # (K,)
    P: np.ndarray           # (K, K) transition matrix, rows sum to 1
    pi0: np.ndarray         # initial distribution
    loglik: float
    n_iter: int
    converged: bool
    filtered: np.ndarray    # (T, K)
    smoothed: np.ndarray    # (T, K)

    @property
    def expected_duration(self) -> np.ndarray:
        """Mean days spent in each state per visit: 1 / (1 - P_kk)."""
        return 1 / (1 - np.diag(self.P))

    @property
    def stationary(self) -> np.ndarray:
        """Long-run share of time in each state (left eigenvector of P for eigenvalue 1)."""
        w, v = np.linalg.eig(self.P.T)
        s = np.real(v[:, np.argmin(abs(w - 1))])
        return s / s.sum()

    def next_day_probs(self) -> np.ndarray:
        """P(s_{T+1} | r_1..r_T) = filtered_T @ P  (real-time, uses data through T)."""
        return self.filtered[-1] @ self.P


def hamilton_filter(r, mu, sigma, P, pi0):
    """Forward pass. Returns filtered probs (T,K), one-step predicted probs (T,K), log-likelihood."""
    T, K = r.size, mu.size
    dens = stats.norm.pdf(r[:, None], mu[None, :], sigma[None, :])
    filt, pred = np.empty((T, K)), np.empty((T, K))
    ll, p = 0.0, pi0
    for t in range(T):
        pred[t] = p
        joint = p * dens[t]
        c = joint.sum()
        if c <= 0 or not np.isfinite(c):
            raise FloatingPointError("density underflow in Hamilton filter")
        filt[t] = joint / c
        ll += np.log(c)
        p = filt[t] @ P
    return filt, pred, ll


def kim_smoother(filt, pred, P):
    """Backward pass: smoothed probs and expected transition counts xi_sum[i, j]."""
    T, K = filt.shape
    sm = np.empty_like(filt)
    sm[-1] = filt[-1]
    xi_sum = np.zeros((K, K))
    for t in range(T - 2, -1, -1):
        ratio = sm[t + 1] / np.maximum(pred[t + 1], 1e-300)
        xi = filt[t][:, None] * P * ratio[None, :]
        xi_sum += xi
        sm[t] = xi.sum(axis=1)
    return sm, xi_sum


def fit_ms(r, k: int = N_REGIMES, max_iter: int = 1000, tol: float = 1e-8, seed: int = SEED) -> MSFit:
    """EM with several starts (quantile-based plus seeded random); keeps the best log-likelihood."""
    r = np.asarray(r, dtype=float)
    if r.ndim != 1 or r.size < 250 or not np.isfinite(r).all():
        raise ValueError("fit_ms: need >= 250 finite returns")
    if k != 2:
        raise NotImplementedError("this implementation is validated for 2 regimes")
    rng = np.random.default_rng(seed)
    sd = r.std()
    starts = [(np.array([sd * 0.7, sd * 2.0]), np.array([[0.98, 0.02], [0.05, 0.95]]))]
    for _ in range(4):
        starts.append((sd * np.sort(rng.uniform(0.4, 2.5, 2)),
                       np.array([[p := rng.uniform(0.85, 0.995), 1 - p], [1 - (q := rng.uniform(0.7, 0.99)), q]])))
    best = None
    for sig0, P0 in starts:
        mu, sigma, P, pi0 = np.full(2, r.mean()), sig0.copy(), P0.copy(), np.array([0.5, 0.5])
        prev, conv = -np.inf, False
        for it in range(1, max_iter + 1):
            filt, pred, ll = hamilton_filter(r, mu, sigma, P, pi0)
            sm, xi = kim_smoother(filt, pred, P)
            w = sm.sum(axis=0)
            mu = (sm * r[:, None]).sum(0) / w
            sigma = np.sqrt(np.maximum((sm * (r[:, None] - mu) ** 2).sum(0) / w, 1e-12))
            P = xi / xi.sum(axis=1, keepdims=True)
            pi0 = sm[0]
            if ll - prev < tol:
                conv = True
                break
            prev = ll
        filt, pred, ll = hamilton_filter(r, mu, sigma, P, pi0)
        sm, _ = kim_smoother(filt, pred, P)
        if best is None or ll > best.loglik + 1e-9:
            best = MSFit(mu, sigma, P, pi0, ll, it, conv, filt, sm)
    order = np.argsort(best.sigma)                     # state 0 = low vol
    if not (order == np.arange(2)).all():
        best = MSFit(best.mu[order], best.sigma[order], best.P[np.ix_(order, order)], best.pi0[order],
                     best.loglik, best.n_iter, best.converged, best.filtered[:, order], best.smoothed[:, order])
    return best


def regime_var_es(mu: float, sigma: float, alpha: float) -> dict[str, float]:
    """Gaussian VaR/ES inside one regime: VaR = -mu + sigma z_a ; ES = -mu + sigma phi(z_a)/(1-a)."""
    z = stats.norm.ppf(alpha)
    var, es = -mu + sigma * z, -mu + sigma * stats.norm.pdf(z) / (1 - alpha)
    return {"var_log": float(var), "es_log": float(es), "var_simple": float(1 - np.exp(-var))}


def mixture_var_es(weights, mu, sigma, alpha: float, n: int = N_MC_PATHS, seed: int = SEED) -> dict[str, float]:
    """Next-day VaR/ES from the regime mixture sum_k w_k N(mu_k, sigma_k^2).

    VaR is solved exactly (root of the mixture CDF); ES exactly via the normal partial expectation:
    E[L; L >= v] = sum_k w_k [ (-mu_k) Phi(c_k) + sigma_k phi(c_k) ],  c_k = (-v - mu_k)/sigma_k,
    and ES_simple uses E[e^r; r <= -v] = exp(mu_k + sigma_k^2/2) Phi(c_k - sigma_k).
    A 10,000-path Monte Carlo check (seed 42) is returned alongside.
    """
    w, mu, sigma = map(np.asarray, (weights, mu, sigma))
    cdf = lambda x: float((w * stats.norm.cdf((x - mu) / sigma)).sum())  # noqa: E731
    lo, hi = float((mu - 20 * sigma).min()), float((mu + 20 * sigma).max())
    q = optimize.brentq(lambda x: cdf(x) - (1 - alpha), lo, hi, xtol=1e-14)
    v = -q
    c = (q - mu) / sigma
    es = float((w * (-mu * stats.norm.cdf(c) + sigma * stats.norm.pdf(c))).sum() / (1 - alpha))
    # simple loss 1 - e^r on the tail r <= q:  E[e^r; r <= q] = exp(mu + sigma^2/2) Phi(c - sigma)
    es_simple = float((w * (stats.norm.cdf(c) - np.exp(mu + sigma ** 2 / 2) * stats.norm.cdf(c - sigma))).sum()
                      / (1 - alpha))
    rng = np.random.default_rng(seed)
    s = rng.choice(len(w), size=n, p=w)
    sims = rng.normal(mu[s], sigma[s])
    loss = -sims
    v_mc = float(np.quantile(loss, alpha, method="inverted_cdf"))
    return {"var_log": float(v), "es_log": es, "var_simple": float(1 - np.exp(-v)),
            "es_simple": es_simple, "var_log_mc": v_mc, "es_log_mc": float(loss[loss >= v_mc].mean())}


def simulate_ms(n: int, mu, sigma, P, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """Simulate returns and states from a 2-state MS model (for validating the estimator)."""
    rng = np.random.default_rng(seed)
    s = np.empty(n, dtype=int)
    s[0] = 0
    for t in range(1, n):
        s[t] = rng.choice(2, p=P[s[t - 1]])
    return rng.normal(np.asarray(mu)[s], np.asarray(sigma)[s]), s
