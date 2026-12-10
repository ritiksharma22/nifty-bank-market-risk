"""Data and calculations behind the Streamlit dashboard, kept free of Streamlit so they can be unit-tested.

Everything is read from `reports/` (written by `make run`); the dashboard never needs the raw data or the
database, so it also runs on Streamlit Community Cloud. Interactive "what-if" tools recompute with the
project's own tested functions (Kupiec, mixture VaR, limit calibration) - nothing is re-implemented here.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from risk1.backtest import TL_BOUNDS, TL_DAYS, kupiec_pof, traffic_light
from risk1.limits import K_GRID, ROUND_STEP, calibration_multiplier, round_up
from risk1.models import METHOD_LABELS
from risk1.regimes import mixture_var_es
from risk1.stats_tools import acf, robust_t_fit

METHODS = ["historical", "gaussian_mc", "student_t_mc", "garch_t", "ms_mixture"]

METHOD_INFO = {
    "historical": ("Historical simulation",
                   "Uses the last returns exactly as they happened: tomorrow's loss is assumed to look like one of "
                   "the past days. No distribution is assumed, but it only knows crises that are in its window."),
    "gaussian_mc": ("Gaussian (normal) Monte Carlo",
                    "Fits a bell curve (mean and standard deviation) and simulates 10,000 days from it. Simple, "
                    "but the bell curve has thin tails, so it underestimates extreme losses."),
    "student_t_mc": ("Student-t Monte Carlo",
                     "Like the Gaussian model but with a fat-tailed Student-t curve, fitted by maximum likelihood. "
                     "Captures extreme days better; still assumes risk is constant over time."),
    "garch_t": ("GARCH(1,1) with Student-t shocks",
                "Volatility changes every day: a big move today raises tomorrow's risk, which then decays back "
                "to normal. The forecast adapts quickly when markets turn turbulent."),
    "ms_mixture": ("Two-state Markov switching",
                   "The market is either in a calm or a stressed state. The model estimates the probability of "
                   "being stressed tomorrow and blends the two states' loss distributions."),
}

GLOSSARY = {
    "Log return": "ln(P_t / P_{t-1}). Close to the percentage change for small moves; adds up over days.",
    "Simple loss": "Fraction of portfolio value lost: 1 - exp(-log loss). This is what converts to rupees.",
    "VaR (Value-at-Risk)": "A loss threshold: at 99%, a loss that should be exceeded on only about 1 day in 100.",
    "ES (Expected Shortfall)": "The average loss on the days that are worse than VaR. Always at least as large as VaR.",
    "Confidence level": "95% or 99%: how rare the bad days are that VaR describes (1 in 20 or 1 in 100).",
    "Volatility": "Standard deviation of returns, annualised with sqrt(252). A measure of how much prices move.",
    "Exception": "A day whose actual loss was larger than the VaR forecast made the day before.",
    "Backtest": "Checking past forecasts against what actually happened, using only data available at the time.",
    "Kupiec test": "Asks whether the number of exceptions is consistent with the confidence level (e.g. 1%).",
    "p-value": "How surprising the result would be if the model were right. Below 0.05 we say 'rejected'.",
    "Basel traffic light": "Regulators' colour code for 99% VaR exceptions in 250 days: Green 0-4, Yellow 5-9, Red 10+.",
    "ES ratio": "Actual average loss on exception days / forecast ES on those days. 1 = ES well calibrated; >1 = too low.",
    "GARCH persistence": "alpha + beta: how strongly today's volatility carries into tomorrow (close to 1 = long memory).",
    "Half-life": "Days for a volatility shock to lose half its effect: ln(0.5) / ln(alpha + beta).",
    "Regime": "A hidden market state (calm or stressed) with its own average return and volatility.",
    "Smoothed probability": "Regime probability using the whole sample (hindsight). Not available in real time.",
    "Filtered probability": "Regime probability using only data up to that day (real time).",
    "Calibration multiplier k": "Factor applied to VaR so that past exceptions fall to the expected number.",
    "Utilisation": "Today's calibrated VaR divided by the limit. 80% triggers a warning; 100% is a breach.",
    "Skewness": "Asymmetry. Negative = big losses are more common than big gains of the same size.",
    "Excess kurtosis": "Tail weight versus a normal curve (normal = 0). Large = extreme days are far more common.",
    "Ljung-Box test": "Tests whether returns (or squared returns) are correlated with their own past.",
    "Drawdown": "Fall from the highest level reached so far.",
}


class DashboardDataError(RuntimeError):
    """Pipeline outputs needed by the dashboard are missing."""


REQUIRED = ["models/summary.json", "models/conditional_series.csv", "backtest/summary.json",
            "backtest/backtest_daily.csv", "eda/summary.json", "eda/rolling_vol_NSEBANK.csv",
            "limits/summary.json"]


def load_dashboard_data(reports: Path) -> dict:
    """Load every output the dashboard shows. Optional files (benchmark, repo, quality report) may be absent."""
    reports = Path(reports)
    missing = [p for p in REQUIRED if not (reports / p).exists()]
    if missing:
        raise DashboardDataError(f"Missing outputs: {missing}.")
    j = lambda p: json.loads((reports / p).read_text())  # noqa: E731
    c = lambda p: pd.read_csv(reports / p, index_col=0, parse_dates=True)  # noqa: E731
    ms, bs, es, ls = j("models/summary.json"), j("backtest/summary.json"), j("eda/summary.json"), j("limits/summary.json")
    cond = c("models/conditional_series.csv")
    cond["garch_vol_ann_pct"] = cond["garch_sigma"] * np.sqrt(252) * 100
    cond["realised_vol_21d_pct"] = cond["realised_vol_21d"] * 100
    d = {"data_status": ms["data_status"], "last_date": ms["sample"]["last"], "models": ms, "backtest_summary": bs,
         "eda": es, "limits": ls, "var_es": pd.DataFrame(ms["var_es"]), "evaluation": pd.DataFrame(bs["evaluation"]),
         "backtest": pd.read_csv(reports / "backtest/backtest_daily.csv", index_col="date", parse_dates=True),
         "conditional": cond, "returns": {"NSEBANK": c("eda/rolling_vol_NSEBANK.csv")},
         "recommended": bs["recommendation"]["method"], "labels": METHOD_LABELS}
    if (reports / "eda/rolling_vol_NSEI.csv").exists():
        d["returns"]["NSEI"] = c("eda/rolling_vol_NSEI.csv")
    d["repo"] = c("eda/repo_in_effect.csv") if (reports / "eda/repo_in_effect.csv").exists() else None
    d["drawdowns"] = (pd.read_csv(reports / "eda/drawdown_episodes.csv")
                      if (reports / "eda/drawdown_episodes.csv").exists() else None)
    q = reports / "data_quality_report.md"
    d["quality_md"] = q.read_text() if q.exists() else None
    return d


# ---------------------------------------------------------------- conversions
def inr_table(var_es: pd.DataFrame, value: float, conf: float, labels: dict[str, str]) -> pd.DataFrame:
    """Next-day VaR/ES in INR: value x simple loss (1 - e^-v for VaR; tail mean of simple losses for ES)."""
    if value < 0:
        raise ValueError("portfolio value must be non-negative")
    t = var_es[var_es.conf == conf].copy()
    return pd.DataFrame({"Method": t.method.map(labels), "Type": t.type,
                         "VaR (% of value)": (t.var_simple * 100).round(2),
                         "ES (% of value)": (t.es_simple * 100).round(2),
                         "VaR (INR)": (t.var_simple * value).round(0),
                         "ES (INR)": (t.es_simple * value).round(0)})


def full_var_table(var_es: pd.DataFrame, labels: dict[str, str]) -> pd.DataFrame:
    """Every VaR/ES number for both levels, log and simple, with the closed-form or MC cross-check."""
    t = var_es.copy()
    out = pd.DataFrame({"Method": t.method.map(labels), "Type": t.type, "Confidence": (t.conf * 100).round(0),
                        "VaR log %": t.var_log * 100, "ES log %": t.es_log * 100,
                        "VaR simple %": t.var_simple * 100, "ES simple %": t.es_simple * 100})
    if "var_log_closed" in t:
        out["Closed-form VaR %"] = t["var_log_closed"] * 100
        out["Closed-form ES %"] = t["es_log_closed"] * 100
    if "var_log_mc" in t:
        out["MC check VaR %"] = t["var_log_mc"] * 100
        out["MC check ES %"] = t["es_log_mc"] * 100
    return out.round(4)


def exceptions_frame(bt: pd.DataFrame, method: str, conf: float) -> pd.DataFrame:
    """Realised loss vs VaR forecast for one method and level, with an exception flag."""
    col = f"{method}_var{int(conf * 100)}"
    if col not in bt:
        raise KeyError(f"{col} not in backtest output")
    es_col = f"{method}_es{int(conf * 100)}"
    out = pd.DataFrame({"loss_pct": bt["loss"] * 100, "var_pct": bt[col] * 100, "es_pct": bt[es_col] * 100})
    out["exception"] = bt["loss"] > bt[col]
    return out


def exceptions_by_year(bt: pd.DataFrame, conf: float) -> pd.DataFrame:
    k = int(conf * 100)
    rows = {}
    for m in METHODS:
        rows[METHOD_LABELS[m]] = (bt["loss"] > bt[f"{m}_var{k}"]).groupby(bt.index.year).sum()
    out = pd.DataFrame(rows)
    out.insert(0, "Days", bt["loss"].groupby(bt.index.year).size())
    out.index.name = "Year"
    return out


def rolling_exceptions(bt: pd.DataFrame, method: str, days: int = TL_DAYS) -> pd.DataFrame:
    """Trailing `days`-day 99% exception count and its Basel zone, for the traffic-light chart."""
    cnt = (bt["loss"] > bt[f"{method}_var99"]).astype(int).rolling(days).sum().dropna()
    return pd.DataFrame({"exceptions": cnt.astype(int), "zone": cnt.astype(int).map(traffic_light)})


# ---------------------------------------------------------------- return shape
def index_level(log_ret: pd.Series, base: float = 100.0) -> pd.Series:
    """Index level rebuilt from log returns, starting at `base`: base * exp(cumulative sum)."""
    return base * np.exp(log_ret.cumsum())


def drawdown_series(level: pd.Series) -> pd.Series:
    return level / level.cummax() - 1


def histogram_with_fits(r: pd.Series, bins: int = 120, clip: float = 0.08) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Histogram (density) of returns within +/- clip, plus normal and Student-t density curves."""
    x = r.to_numpy()
    counts, edges = np.histogram(x, bins=bins, range=(-clip, clip), density=False)
    width = edges[1] - edges[0]
    dens = counts / (x.size * width)
    hist = pd.DataFrame({"return_pct": (edges[:-1] + width / 2) * 100, "density": dens})
    grid = np.linspace(-clip, clip, 400)
    mu, sd = x.mean(), x.std(ddof=1)
    df_, loc, sc = robust_t_fit(x)
    curves = pd.concat([
        pd.DataFrame({"return_pct": grid * 100, "density": stats.norm.pdf(grid, mu, sd), "curve": "Normal (same mean, sd)"}),
        pd.DataFrame({"return_pct": grid * 100, "density": stats.t.pdf(grid, df_, loc, sc),
                      "curve": f"Student-t (df {df_:.1f})"})])
    share_outside = float((np.abs(x) > clip).mean())
    return hist, curves, {"df": df_, "mu": mu, "sd": sd, "share_outside_clip": share_outside}


def qq_data(r: pd.Series) -> pd.DataFrame:
    """Standardised sorted returns against normal quantiles (plotting positions (i-0.5)/n)."""
    z = np.sort((r - r.mean()) / r.std(ddof=1))
    q = stats.norm.ppf((np.arange(1, z.size + 1) - 0.5) / z.size)
    return pd.DataFrame({"normal_quantile": q, "standardised_return": z})


def acf_table(r: pd.Series, lags: int = 20) -> pd.DataFrame:
    rho_r, rho_r2 = acf(r, lags)[1:], acf(r ** 2, lags)[1:]
    band = 1.96 / math.sqrt(len(r))
    return pd.DataFrame({"lag": np.arange(1, lags + 1), "returns": rho_r, "squared returns": rho_r2, "band": band})


def tail_frequency(r: pd.Series, thresholds_sd=(2, 3, 4, 5)) -> pd.DataFrame:
    """Observed vs normal-predicted frequency of moves beyond k standard deviations (both tails)."""
    z = (r - r.mean()) / r.std(ddof=1)
    rows = []
    for k in thresholds_sd:
        obs = int((z.abs() > k).sum())
        exp = 2 * stats.norm.sf(k) * len(z)
        rows.append({"Beyond": f"{k} sd", "Observed days": obs, "Normal predicts": round(exp, 2),
                     "Ratio": round(obs / exp, 1) if exp > 0 else np.nan})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- GARCH what-if
def garch_decay_path(garch: dict, sigma_next_ann: float, horizon: int = 120, shock_mult: float = 1.0) -> pd.DataFrame:
    """Expected annualised volatility h days ahead after optionally scaling tomorrow's vol by `shock_mult`.

    E_T[sigma^2_{T+h}] = sbar^2 + (alpha+beta)^(h-1) (sigma^2_{T+1} - sbar^2), with sbar^2 the long-run variance.
    """
    if horizon < 1 or shock_mult <= 0:
        raise ValueError("horizon must be >= 1 and shock_mult > 0")
    pers = garch["alpha"] + garch["beta"]
    lr_var = garch["uncond_vol_ann"] ** 2
    s1 = (sigma_next_ann * shock_mult) ** 2
    h = np.arange(1, horizon + 1)
    var = lr_var + pers ** (h - 1) * (s1 - lr_var)
    return pd.DataFrame({"days_ahead": h, "expected_vol_ann_pct": np.sqrt(var) * 100,
                         "long_run_vol_ann_pct": garch["uncond_vol_ann"] * 100})


# ---------------------------------------------------------------- regime what-if
def regime_what_if(regimes: dict, p_high: float, conf: float) -> dict:
    """Mixture VaR/ES if tomorrow's probability of the stressed state were `p_high` (log loss)."""
    if not 0 <= p_high <= 1:
        raise ValueError("p_high must be in [0, 1]")
    res = mixture_var_es([1 - p_high, p_high], regimes["mu_daily"], regimes["sigma_daily"], conf)
    return {"var_log": res["var_log"], "es_log": res["es_log"], "var_simple": res["var_simple"],
            "es_simple": res["es_simple"]}


# ---------------------------------------------------------------- Kupiec what-if
def kupiec_explain(x: int, n: int, conf: float, alpha: float = 0.05) -> dict:
    k = kupiec_pof(x, n, 1 - conf)
    k["verdict"] = "rejected" if k["pvalue"] < alpha else "not rejected"
    k["zone_if_250"] = traffic_light(x) if n == TL_DAYS and conf == 0.99 else None
    return k


# ---------------------------------------------------------------- limit what-if
def limit_what_if(bt: pd.DataFrame, method: str, current_var_log: float, k: float | None = None,
                  pctl: float = 90, warn: float = 0.8, round_step: float = ROUND_STEP) -> dict:
    """Recompute the limit framework with user-chosen settings (k=None uses the automatic calibration)."""
    if not 50 <= pctl <= 99.9 or not 0 < warn < 1:
        raise ValueError("percentile must be in [50, 99.9] and warning level in (0, 1)")
    col = f"{method}_var99"
    cal = calibration_multiplier(bt["loss"], bt[col])
    k_used = cal["k"] if k is None else float(k)
    if not K_GRID[0] <= k_used <= K_GRID[-1]:
        raise ValueError(f"k must be within [{K_GRID[0]}, {K_GRID[-1]}]")
    cal_simple = 1 - np.exp(-k_used * bt[col])
    limit = round_up(float(np.percentile(cal_simple, pctl)), round_step)
    cur = float(1 - np.exp(-k_used * current_var_log))
    util = cur / limit
    return {"k_auto": cal["k"], "k": k_used, "exceptions_at_k": int((bt["loss"] > k_used * bt[col]).sum()),
            "expected": 0.01 * len(bt), "limit": limit, "current": cur, "utilisation": util,
            "status": "BREACH" if util >= 1 else ("WARNING" if util >= warn else "OK"),
            "days_above_limit": float((cal_simple > limit).mean()),
            "days_above_warning": float((cal_simple > warn * limit).mean()),
            "series": pd.DataFrame({"calibrated_var_pct": cal_simple * 100}, index=bt.index)}


def zone_bounds() -> tuple[int, int]:
    return TL_BOUNDS
