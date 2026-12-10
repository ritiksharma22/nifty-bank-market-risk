"""GARCH(1,1) with standardised Student-t innovations, by maximum likelihood (scipy).

Model (returns in PERCENT, x_t = 100 r_t, for numerical stability):
    x_t = mu + e_t,   e_t = sigma_t z_t,   z_t ~ standardised t(nu)  (mean 0, variance 1)
    sigma_t^2 = omega + alpha e_{t-1}^2 + beta sigma_{t-1}^2
Constraints: omega > 0, alpha >= 0, beta >= 0, alpha + beta < 1, nu > 2.

Standardised-t log density of e given sigma^2:
    log G((nu+1)/2) - log G(nu/2) - 0.5 log(pi (nu-2)) - 0.5 log sigma^2
      - (nu+1)/2 * log(1 + e^2 / (sigma^2 (nu-2)))

Initial variance sigma_1^2 uses the exponential backcast of the `arch` package:
    sum_{j} 0.94^j e_j^2 weighted over the first 75 observations (normalised).

No look-ahead: sigma_t depends on e_1..e_{t-1} only. The one-day-ahead forecast uses data through T.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import integrate, optimize, signal, special, stats

PARAMS = ("mu", "omega", "alpha", "beta", "nu")


@dataclass
class GarchFit:
    mu: float
    omega: float
    alpha: float
    beta: float
    nu: float
    loglik: float
    n: int
    converged: bool
    se: dict[str, float]

    @property
    def persistence(self) -> float:
        return self.alpha + self.beta

    @property
    def half_life_days(self) -> float:
        """Days for a variance shock to decay by half: ln(0.5) / ln(alpha + beta)."""
        return float(np.log(0.5) / np.log(self.persistence))

    @property
    def uncond_vol_ann(self) -> float:
        """sqrt(252 * omega / (1 - alpha - beta)) converted from percent to decimal."""
        return float(np.sqrt(252 * self.omega / (1 - self.persistence)) / 100)

    def to_dict(self) -> dict:
        d = asdict(self)
        d.update(persistence=self.persistence, half_life_days=self.half_life_days,
                 uncond_vol_ann=self.uncond_vol_ann)
        return d


def backcast(e: np.ndarray) -> float:
    """arch-style exponential backcast for the starting variance."""
    tau = min(75, e.size)
    w = 0.94 ** np.arange(tau)
    return float((w / w.sum()) @ (e[:tau] ** 2))


def conditional_variance(e: np.ndarray, omega: float, alpha: float, beta: float, s2_0: float) -> np.ndarray:
    """sigma_t^2 for t = 1..n (+ the forecast for n+1 as the last element), via a linear filter.

    sigma_t^2 - beta sigma_{t-1}^2 = omega + alpha e_{t-1}^2, with e_0^2 := s2_0 and sigma_0^2 := s2_0.
    """
    drive = omega + alpha * np.concatenate([[s2_0], e ** 2])
    out, _ = signal.lfilter([1.0], [1.0, -beta], drive, zi=[beta * s2_0])
    return out


def _std_t_logpdf(e: np.ndarray, s2: np.ndarray, nu: float) -> np.ndarray:
    return (special.gammaln((nu + 1) / 2) - special.gammaln(nu / 2) - 0.5 * np.log(np.pi * (nu - 2))
            - 0.5 * np.log(s2) - (nu + 1) / 2 * np.log1p(e * e / (s2 * (nu - 2))))


def neg_loglik(theta: np.ndarray, x: np.ndarray, s2_0: float) -> float:
    mu, omega, alpha, beta, nu = theta
    if omega <= 0 or alpha < 0 or beta < 0 or alpha + beta >= 1 or nu <= 2:
        return 1e12
    e = x - mu
    s2 = conditional_variance(e, omega, alpha, beta, s2_0)[:-1]
    ll = _std_t_logpdf(e, s2, nu).sum()
    return float(-ll) if np.isfinite(ll) else 1e12


def _numerical_se(f, theta: np.ndarray) -> np.ndarray:
    """Standard errors from the inverse of a central-difference Hessian of the negative log-lik."""
    k = theta.size
    h = 1e-4 * np.maximum(np.abs(theta), 1e-2)
    H = np.zeros((k, k))
    for i in range(k):
        for j in range(i, k):
            ei, ej = np.eye(k)[i] * h[i], np.eye(k)[j] * h[j]
            H[i, j] = H[j, i] = (f(theta + ei + ej) - f(theta + ei - ej) - f(theta - ei + ej)
                                 + f(theta - ei - ej)) / (4 * h[i] * h[j])
    try:
        cov = np.linalg.inv(H)
        return np.sqrt(np.where(np.diag(cov) > 0, np.diag(cov), np.nan))
    except np.linalg.LinAlgError:
        return np.full(k, np.nan)


def fit_garch_t(r: np.ndarray, compute_se: bool = True) -> GarchFit:
    """Fit GARCH(1,1)-t to daily log returns r (decimal). Parameters are in percent units."""
    r = np.asarray(r, dtype=float)
    if r.ndim != 1 or r.size < 250 or not np.isfinite(r).all():
        raise ValueError("fit_garch_t: need >= 250 finite returns")
    x = 100 * r
    s2_0 = backcast(x - x.mean())
    var = x.var()
    cons = [{"type": "ineq", "fun": lambda t: 0.9999 - t[2] - t[3]}]
    bounds = [(-10 * abs(x.mean()) - 1, 10 * abs(x.mean()) + 1), (1e-8, 10 * var), (0, 1), (0, 1), (2.05, 200)]
    best = None
    for a0, b0, n0 in ((0.05, 0.90, 8.0), (0.10, 0.85, 5.0), (0.03, 0.95, 12.0)):
        th0 = np.array([x.mean(), var * (1 - a0 - b0), a0, b0, n0])
        res = optimize.minimize(neg_loglik, th0, args=(x, s2_0), method="SLSQP", bounds=bounds,
                                constraints=cons, options={"maxiter": 500, "ftol": 1e-10})
        if best is None or res.fun < best.fun:
            best = res
    theta = best.x
    se = _numerical_se(lambda t: neg_loglik(t, x, s2_0), theta) if compute_se else np.full(5, np.nan)
    return GarchFit(*map(float, theta), loglik=float(-best.fun), n=int(r.size),
                    converged=bool(best.success), se=dict(zip(PARAMS, map(float, se))))


def conditional_vol(fit: GarchFit, r: np.ndarray) -> np.ndarray:
    """sigma_t (decimal) for t = 1..n+1; element t uses returns through t-1 only."""
    x = 100 * np.asarray(r, dtype=float)
    e = x - fit.mu
    return np.sqrt(conditional_variance(e, fit.omega, fit.alpha, fit.beta, backcast(e))) / 100


def std_t_var_es(nu: float, alpha: float) -> tuple[float, float]:
    """VaR and ES (positive, loss side) of a unit-variance standardised t(nu)."""
    c = np.sqrt((nu - 2) / nu)
    q = stats.t.ppf(alpha, nu)
    es = stats.t.pdf(q, nu) / (1 - alpha) * (nu + q * q) / (nu - 1)
    return float(c * q), float(c * es)


def garch_var_es(fit: GarchFit, sigma_next: float, alpha: float) -> dict[str, float]:
    """One-day conditional VaR/ES (log loss) given the next-day sigma (decimal).

    VaR = -mu + sigma q_a ;  ES = -mu + sigma ES_a  for the standardised t. Simple-loss VaR is
    1 - exp(-VaR); simple ES is evaluated by quadrature of 1 - exp(-L) over the tail.
    """
    mu = fit.mu / 100
    q, es = std_t_var_es(fit.nu, alpha)
    var_log, es_log = -mu + sigma_next * q, -mu + sigma_next * es
    c = np.sqrt((fit.nu - 2) / fit.nu)
    # E[1 - exp(-L) | L >= VaR], L = -mu - sigma c T  ->  integrate over T <= -t_a
    lo = stats.t.ppf(1e-12, fit.nu)
    num, _ = integrate.quad(
        lambda t: (1 - np.exp(mu + sigma_next * c * t)) * stats.t.pdf(t, fit.nu), lo, stats.t.ppf(1 - alpha, fit.nu))
    return {"var_log": float(var_log), "es_log": float(es_log), "var_simple": float(1 - np.exp(-var_log)),
            "es_simple": float(num / (1 - alpha)), "sigma_next": float(sigma_next)}


def simulate_garch_t(n: int, mu: float, omega: float, alpha: float, beta: float, nu: float,
                     seed: int = 42) -> np.ndarray:
    """Simulate percent returns from GARCH(1,1)-t (used to validate the estimator)."""
    rng = np.random.default_rng(seed)
    z = rng.standard_t(nu, n + 500) * np.sqrt((nu - 2) / nu)
    s2 = omega / (1 - alpha - beta)
    x = np.empty(n + 500)
    for t in range(n + 500):
        e = np.sqrt(s2) * z[t]
        x[t] = mu + e
        s2 = omega + alpha * e * e + beta * s2
    return x[500:]
