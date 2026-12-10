"""Phase 4: rolling out-of-sample backtest, Kupiec POF test, Basel traffic light, method recommendation.

Design (no look-ahead): for each day t after the first W = 500 returns, every model is estimated on
returns t-W .. t-1 only and produces a one-day VaR/ES forecast for day t, which is then compared with
the realised loss on day t.

* historical, Gaussian MC, Student-t MC, GARCH(1,1)-t: re-estimated every day.
* Markov switching: parameters re-estimated every MS_REFIT_EVERY days (EM is ~10x slower); between
  refits the Hamilton filter is run daily on the current window, so regime probabilities stay real-time.
* Monte Carlo methods draw N_MC_PATHS paths from default_rng(SEED) in every window (common random
  numbers across days, fully reproducible).

Kupiec (1995) proportion-of-failures test, x exceptions in N days at VaR level p = 1 - conf:
    LR = -2 ln[(1-p)^(N-x) p^x] + 2 ln[(1-x/N)^(N-x) (x/N)^x]  ~ chi2(1)   (0 ln 0 := 0)
Basel traffic light (99% VaR, last 250 days): Green 0-4, Yellow 5-9, Red 10+ exceptions.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from risk1 import db as dbm
from risk1.config import CONF_LEVELS, DEFAULT_DB, N_MC_PATHS, PORTFOLIO_SYMBOL, REPORTS_DIR, SEED
from risk1.garch import conditional_vol, fit_garch_t, garch_var_es
from risk1.regimes import fit_ms, hamilton_filter, mixture_var_es
from risk1.stats_tools import robust_t_fit
from risk1.var_es import tail_measures

WINDOW = 500
MS_REFIT_EVERY = 21
TL_DAYS = 250
TL_BOUNDS = (4, 9)          # green <= 4 < yellow <= 9 < red
METHODS = ["historical", "gaussian_mc", "student_t_mc", "garch_t", "ms_mixture"]


# ---------------- statistics ----------------
def kupiec_pof(x: int, n: int, p: float) -> dict[str, float]:
    """Kupiec POF likelihood ratio and p-value (chi-square, 1 df)."""
    if n <= 0 or not 0 <= x <= n or not 0 < p < 1:
        raise ValueError(f"kupiec_pof: invalid x={x}, n={n}, p={p}")

    def xlogy(a: float, b: float) -> float:
        return 0.0 if a == 0 else a * np.log(b)

    phat = x / n
    ll0 = xlogy(n - x, 1 - p) + xlogy(x, p)
    ll1 = xlogy(n - x, 1 - phat) + xlogy(x, phat)
    lr = max(-2 * (ll0 - ll1), 0.0)
    return {"x": int(x), "n": int(n), "expected": n * p, "rate": phat, "LR": float(lr),
            "pvalue": float(stats.chi2.sf(lr, 1))}


def traffic_light(n_exceptions: int) -> str:
    """Basel zone for the number of 99% VaR exceptions in 250 days."""
    g, y = TL_BOUNDS
    return "green" if n_exceptions <= g else ("yellow" if n_exceptions <= y else "red")


def rolling_zone_shares(exceed: pd.Series, days: int = TL_DAYS) -> dict[str, float]:
    """Share of all rolling `days`-day windows that fall in each traffic-light zone."""
    counts = exceed.astype(int).rolling(days).sum().dropna().astype(int)
    if counts.empty:
        raise ValueError("rolling_zone_shares: fewer observations than the window")
    zones = counts.map(traffic_light)
    return {z: float((zones == z).mean()) for z in ("green", "yellow", "red")} | {"n_windows": int(len(zones))}


# ---------------- forecasting ----------------
def _from_sims(sims: np.ndarray) -> dict[float, tuple[float, float]]:
    out = {}
    for a in CONF_LEVELS:
        t = tail_measures(sims, a)
        out[a] = (t["var_log"], t["es_log"])
    return out


def forecast_window(w: np.ndarray, ms_params: tuple | None) -> dict[str, dict[float, tuple[float, float]]]:
    """VaR/ES forecasts (log loss) for the day after window w, for every method and level."""
    rng_seed = SEED
    f: dict[str, dict[float, tuple[float, float]]] = {}
    f["historical"] = _from_sims(w)
    mu, sd = w.mean(), w.std(ddof=1)
    f["gaussian_mc"] = _from_sims(np.random.default_rng(rng_seed).normal(mu, sd, N_MC_PATHS))
    df, loc, sc = robust_t_fit(w)
    f["student_t_mc"] = _from_sims(loc + sc * np.random.default_rng(rng_seed).standard_t(df, N_MC_PATHS))
    g = fit_garch_t(w, compute_se=False)
    s_next = float(conditional_vol(g, w)[-1])
    f["garch_t"] = {a: (lambda d: (d["var_log"], d["es_log"]))(garch_var_es(g, s_next, a)) for a in CONF_LEVELS}
    if ms_params is not None:
        m_mu, m_sig, m_P, m_pi0 = ms_params
        filt, _, _ = hamilton_filter(w, m_mu, m_sig, m_P, m_pi0)
        wts = filt[-1] @ m_P
        f["ms_mixture"] = {a: (lambda d: (d["var_log"], d["es_log"]))(mixture_var_es(wts, m_mu, m_sig, a))
                           for a in CONF_LEVELS}
    f["_diag"] = {"garch_converged": g.converged, "garch_persistence": g.persistence}
    return f


def run_backtest(r: pd.Series, window: int = WINDOW, ms_refit: int = MS_REFIT_EVERY,
                 progress: bool = True) -> pd.DataFrame:
    """One row per out-of-sample day: realised loss and each method's VaR/ES at each level."""
    x = r.to_numpy()
    n = x.size
    if n <= window + TL_DAYS:
        raise ValueError(f"need more than {window + TL_DAYS} returns, got {n}")
    rows, ms_params, t0 = [], None, time.time()
    for i, t in enumerate(range(window, n)):
        w = x[t - window:t]                        # data through t-1 only
        if i % ms_refit == 0:
            m = fit_ms(w)
            ms_params = (m.mu, m.sigma, m.P, m.pi0)
        f = forecast_window(w, ms_params)
        row = {"date": r.index[t], "loss": -x[t], "ms_refit_day": i % ms_refit == 0,
               "garch_converged": f["_diag"]["garch_converged"]}
        for meth in METHODS:
            for a in CONF_LEVELS:
                v, e = f[meth][a]
                row[f"{meth}_var{int(a * 100)}"] = v
                row[f"{meth}_es{int(a * 100)}"] = e
        rows.append(row)
        if progress and (i + 1) % 250 == 0:
            print(f"  backtest {i + 1}/{n - window} days, {time.time() - t0:.0f}s", file=sys.stderr)
    return pd.DataFrame(rows).set_index("date")


# ---------------- evaluation ----------------
def evaluate(bt: pd.DataFrame) -> pd.DataFrame:
    """Per method and level: exceptions, Kupiec, ES ratio, traffic light now and over all windows."""
    rows = []
    for meth in METHODS:
        for a in CONF_LEVELS:
            k = int(a * 100)
            var, es = bt[f"{meth}_var{k}"], bt[f"{meth}_es{k}"]
            exc = bt["loss"] > var
            kp = kupiec_pof(int(exc.sum()), len(bt), 1 - a)
            row = {"method": meth, "conf": a, "n_days": kp["n"], "exceptions": kp["x"],
                   "expected": kp["expected"], "exception_rate": kp["rate"], "kupiec_LR": kp["LR"],
                   "kupiec_p": kp["pvalue"], "mean_var": float(var.mean()),
                   # ES check: realised mean loss on exception days / mean forecast ES on those days (ideal ~ 1)
                   "es_ratio": float(bt.loss[exc].mean() / es[exc].mean()) if exc.any() else np.nan}
            if a == 0.99:
                last = int(exc.iloc[-TL_DAYS:].sum())
                row |= {"exceptions_last250": last, "zone_now": traffic_light(last)}
                row |= {f"share_{z}": v for z, v in rolling_zone_shares(exc).items() if z != "n_windows"}
                k250 = kupiec_pof(last, TL_DAYS, 0.01)
                row |= {"kupiec_p_last250": k250["pvalue"]}
            rows.append(row)
    return pd.DataFrame(rows)


def recommend(ev: pd.DataFrame, alpha: float = 0.05) -> dict:
    """Rule-based choice of VaR method (a risk-management input, not investment advice).

    Rules, applied in order:
      R1 exclude methods whose 99% zone over the last 250 days is red;
      R2 exclude methods whose full-period Kupiec test rejects at `alpha` at 99%;
      R3 exclude methods whose full-period Kupiec test rejects at `alpha` at 95%;
      R4 among survivors, take the highest share of rolling 250-day windows in the green zone;
      R5 tie-break (within 1 percentage point of green share) by ES ratio closest to 1, then lowest mean 99% VaR.
    Fallback if nothing survives R1-R3: rank the R1 survivors (all methods if none) by R4/R5 and flag the
    result as a least-bad choice that needs a capital add-on. (Revision note: the first version fell back to
    "lowest share of red windows"; it was replaced after the first real run because it contradicted R1 and R4.)
    """
    e99 = ev[ev.conf == 0.99].set_index("method")
    e95 = ev[ev.conf == 0.95].set_index("method")
    log, alive = [], list(e99.index)
    for rule, test in (("R1 zone now not red", lambda m: e99.loc[m, "zone_now"] != "red"),
                       ("R2 Kupiec 99% not rejected", lambda m: e99.loc[m, "kupiec_p"] >= alpha),
                       ("R3 Kupiec 95% not rejected", lambda m: e95.loc[m, "kupiec_p"] >= alpha)):
        dropped = [m for m in alive if not test(m)]
        alive = [m for m in alive if test(m)]
        log.append({"rule": rule, "dropped": dropped, "remaining": list(alive)})
    fallback = not alive
    if fallback:
        r1 = log[0]["remaining"] or list(e99.index)
        alive = list(r1)
    best_green = e99.loc[alive, "share_green"].max()
    close = [m for m in alive if e99.loc[m, "share_green"] >= best_green - 0.01]
    close.sort(key=lambda m: (abs(e99.loc[m, "es_ratio"] - 1), e99.loc[m, "mean_var"]))
    choice = close[0]
    rule = "R4/R5 green share, then ES ratio, then mean VaR"
    log.append({"rule": ("fallback (no method passed R1-R3), R1 survivors ranked by " if fallback else "") + rule,
                "candidates": close, "chosen": choice})
    return {"method": choice, "fallback": fallback, "rules": log,
            "note": ("No method passed every backtest rule; the choice is the least-bad model and should carry a "
                     "capital add-on." if fallback else ""),
            "label": "Risk-management input, not investment advice."}


# ---------------- entry point ----------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Project 1 backtest")
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    ap.add_argument("--out", type=Path, default=REPORTS_DIR / "backtest")
    ap.add_argument("--window", type=int, default=WINDOW)
    ap.add_argument("--reuse", action="store_true",
                    help="re-evaluate from an existing backtest_daily.csv instead of re-running the forecasts")
    args = ap.parse_args(argv)
    if not args.db.exists():
        print(f"ERROR: database {args.db} not found; run `make data` first.", file=sys.stderr)
        return 2
    con = dbm.connect(args.db)
    try:
        r = dbm.load_returns(con, PORTFOLIO_SYMBOL)
    except LookupError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    finally:
        con.close()
    daily = args.out / "backtest_daily.csv"
    try:
        if args.reuse and daily.exists():
            bt = pd.read_csv(daily, index_col="date", parse_dates=True)
            if bt.index[-1] != r.index[-1]:
                raise ValueError("saved backtest is stale (last date differs from the database); drop --reuse")
        else:
            bt = run_backtest(r, args.window)
        ev = evaluate(bt)
        rec = recommend(ev)
    except (ValueError, FloatingPointError) as exc:
        print(f"BACKTEST ERROR: {exc}", file=sys.stderr)
        return 3
    args.out.mkdir(parents=True, exist_ok=True)
    bt.to_csv(args.out / "backtest_daily.csv")
    ev.to_csv(args.out / "evaluation.csv", index=False)
    summary = {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "data_status": "real NSE data, not simulated", "symbol": PORTFOLIO_SYMBOL,
               "window": args.window, "ms_refit_every": MS_REFIT_EVERY, "seed": SEED, "mc_paths": N_MC_PATHS,
               "first_test_day": str(bt.index[0].date()), "last_test_day": str(bt.index[-1].date()),
               "n_test_days": int(len(bt)), "garch_nonconverged_days": int((~bt.garch_converged).sum()),
               "evaluation": ev.where(ev.notna(), None).to_dict("records"), "recommendation": rec}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(f"OK: {len(bt)} test days, recommended method: {rec['method']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
