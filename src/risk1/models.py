"""Phase 3 entry point: VaR/ES by five methods, GARCH(1,1)-t, 2-state Markov switching.

All estimates use the full sample of NIFTY Bank returns through the last date T. The
"next-day" numbers are forecasts for the first trading day after T and use data through T only.
In-sample conditional series (GARCH sigma_t, filtered regime probabilities) use returns through
t-1 for the state, but full-sample parameters; the Phase 4 backtest re-estimates on rolling windows.

Usage: python -m risk1.models [--db data/risk.db] [--out reports/models]
Exit codes: 0 ok, 2 missing database/series, 3 estimation failure.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from risk1 import db as dbm  # noqa: E402
from risk1.config import CONF_LEVELS, DEFAULT_DB, N_MC_PATHS, PORTFOLIO_SYMBOL, REPORTS_DIR, SEED  # noqa: E402
from risk1.eda import COLORS, GRID, INK, INK2, _finish, _style  # noqa: E402
from risk1.garch import conditional_vol, fit_garch_t, garch_var_es  # noqa: E402
from risk1.regimes import fit_ms, mixture_var_es, regime_var_es  # noqa: E402
from risk1.stats_tools import rolling_vol  # noqa: E402
from risk1.var_es import gaussian_mc, historical, student_t_mc  # noqa: E402

METHOD_LABELS = {"historical": "Historical", "gaussian_mc": "Gaussian MC", "student_t_mc": "Student-t MC",
                 "garch_t": "GARCH(1,1)-t", "ms_mixture": "Markov-switching"}
VAR_C, ES_C = "#257de0", "#f47230"


def run_models(r: pd.Series) -> tuple[dict, dict[str, pd.DataFrame]]:
    """Fit everything on returns r (date-indexed, decimal log returns)."""
    x = r.to_numpy()
    T = r.index[-1]
    summary: dict = {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                     "data_status": "real NSE data, not simulated", "symbol": PORTFOLIO_SYMBOL,
                     "sample": {"first": str(r.index[0].date()), "last": str(T.date()), "n": int(x.size)},
                     "seed": SEED, "mc_paths": N_MC_PATHS, "conf_levels": CONF_LEVELS}
    rows = []

    # 1. Unconditional methods
    for a in CONF_LEVELS:
        for name, fn in (("historical", historical), ("gaussian_mc", gaussian_mc), ("student_t_mc", student_t_mc)):
            res = fn(x, a)
            rows.append({"method": name, "conf": a, "type": "unconditional", **res})

    # 2. GARCH(1,1)-t
    g = fit_garch_t(x)
    sig = conditional_vol(g, x)                  # length n+1: last element = forecast for T+1
    summary["garch"] = g.to_dict()
    summary["garch"]["sigma_next_ann"] = float(sig[-1] * np.sqrt(252))
    for a in CONF_LEVELS:
        rows.append({"method": "garch_t", "conf": a, "type": "conditional", **garch_var_es(g, float(sig[-1]), a)})

    # 3. Markov switching
    m = fit_ms(x)
    w_next = m.next_day_probs()
    summary["regimes"] = {
        "mu_daily": m.mu.tolist(), "sigma_daily": m.sigma.tolist(),
        "vol_ann": (m.sigma * np.sqrt(252)).tolist(), "P": m.P.tolist(),
        "expected_duration_days": m.expected_duration.tolist(), "stationary_share": m.stationary.tolist(),
        "share_days_smoothed_high": float((m.smoothed[:, 1] > 0.5).mean()),
        "filtered_high_last": float(m.filtered[-1, 1]), "next_day_prob_high": float(w_next[1]),
        "loglik": m.loglik, "converged": m.converged, "n_iter": m.n_iter,
        "regime_var_es": {f"{lab}_{a}": regime_var_es(m.mu[k], m.sigma[k], a)
                          for k, lab in enumerate(("low", "high")) for a in CONF_LEVELS},
    }
    for a in CONF_LEVELS:
        res = mixture_var_es(w_next, m.mu, m.sigma, a)
        rows.append({"method": "ms_mixture", "conf": a, "type": "conditional", **res})

    table = pd.DataFrame(rows)
    keep = ["method", "type", "conf", "var_log", "es_log", "var_simple", "es_simple",
            "var_log_closed", "es_log_closed", "var_log_mc", "es_log_mc", "n_tail", "sigma_next"]
    table = table[[c for c in keep if c in table.columns]]
    summary["var_es"] = [{k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in rec.items()}
                         for rec in table.to_dict("records")]

    # Monte Carlo noise diagnostic for the Student-t ES (heavy tail -> noisy tail mean): 100 extra seeds
    from scipy import stats as _st
    from risk1.var_es import tail_measures
    from risk1.stats_tools import robust_t_fit
    df_, loc_, sc_ = robust_t_fit(x)
    es_draws = np.array([tail_measures(loc_ + sc_ * np.random.default_rng(k).standard_t(df_, N_MC_PATHS), 0.99)["es_log"]
                         for k in range(100)])
    summary["mc_noise_student_t_es99"] = {"mean_over_100_seeds": float(es_draws.mean()),
                                          "sd_over_100_seeds": float(es_draws.std(ddof=1))}

    h = summary["var_es"]
    hist99 = next(d for d in h if d["method"] == "historical" and d["conf"] == 0.99)
    gau99 = next(d for d in h if d["method"] == "gaussian_mc" and d["conf"] == 0.99)
    summary["gaussian_vs_historical_99"] = {"var_ratio": gau99["var_log"] / hist99["var_log"],
                                            "es_ratio": gau99["es_log"] / hist99["es_log"]}
    # exceedances of in-sample unconditional historical 99% VaR, by smoothed regime (full-sample labels)
    hi = m.smoothed[:, 1] > 0.5
    exc = -x > hist99["var_log"]
    summary["regimes"]["exceedance_share_in_high_regime"] = float(exc[hi].sum() / max(exc.sum(), 1))

    series = pd.DataFrame({"log_ret": x, "garch_sigma": sig[:-1], "realised_vol_21d": rolling_vol(r, 21).to_numpy(),
                           "p_high_filtered": m.filtered[:, 1], "p_high_smoothed": m.smoothed[:, 1]}, index=r.index)
    return summary, {"var_es_table": table, "conditional_series": series}


def make_figures(summary: dict, tables: dict[str, pd.DataFrame], px: pd.Series, fig_dir: Path) -> list[Path]:
    _style()
    fig_dir.mkdir(parents=True, exist_ok=True)
    made = []
    t = tables["var_es_table"]
    s = tables["conditional_series"]

    # 1. VaR and ES by method (dot plot, both confidence levels)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), sharey=True)
    order = list(METHOD_LABELS)
    for ax, a in zip(axes, CONF_LEVELS):
        sub = t[t.conf == a].set_index("method").loc[order]
        y = np.arange(len(order))
        ax.hlines(y, sub.var_log * 100, sub.es_log * 100, color=GRID, linewidth=3)
        ax.scatter(sub.var_log * 100, y, s=45, color=VAR_C, zorder=3, label="VaR")
        ax.scatter(sub.es_log * 100, y, s=45, color=ES_C, zorder=3, label="ES")
        for yi, (v, e) in enumerate(zip(sub.var_log, sub.es_log)):
            ax.annotate(f"{v:.2%} / {e:.2%}", (e * 100, yi), xytext=(9, 0), textcoords="offset points",
                        va="center", fontsize=7, color=INK2)
        ax.set_yticks(y, [METHOD_LABELS[k] for k in order]); ax.invert_yaxis()
        ax.set_title(f"{a:.0%} confidence"); ax.set_xlabel("One-day log loss (%)")
        ax.set_xlim(0, max(t.es_log) * 100 * 1.45)
    axes[1].legend(loc="upper right")
    p = fig_dir / "fig7_var_es_methods.png"
    _finish(fig, p, f"NIFTY Bank one-day VaR and ES by method (next trading day after {summary['sample']['last']})")
    made.append(p)

    # 2. GARCH conditional vol vs realised vol (same units, one axis)
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.plot(s.index, s.realised_vol_21d * 100, color=INK2, linewidth=1, label="Realised 21-day vol")
    ax.plot(s.index, s.garch_sigma * np.sqrt(252) * 100, color=COLORS[PORTFOLIO_SYMBOL],
            label="GARCH(1,1)-t conditional vol (info to t-1)")
    ax.set_ylabel("Annualised vol (%)"); ax.legend(loc="upper right")
    p = fig_dir / "fig8_garch_vol.png"; _finish(fig, p, "NIFTY Bank: GARCH conditional vs realised volatility"); made.append(p)

    # 3. Regime probability under the price path (stacked panels)
    fig, ax = plt.subplots(2, 1, figsize=(8, 4.8), sharex=True, gridspec_kw={"height_ratios": [2, 1.3]})
    ax[0].plot(px.index, px.to_numpy(), color=COLORS[PORTFOLIO_SYMBOL]); ax[0].set_yscale("log")
    ax[0].set_ylabel("NIFTY Bank (log scale)")
    from matplotlib.ticker import FuncFormatter
    ax[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax[0].yaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}" if str(int(v))[0] in "246" else ""))
    hi = s.p_high_smoothed > 0.5
    for a_ in ax:
        a_.fill_between(s.index, 0, 1, where=hi, transform=a_.get_xaxis_transform(), color=GRID, step="mid",
                        label="high-vol regime (smoothed p > 0.5)")
    ax[1].plot(s.index, s.p_high_smoothed, color=INK, linewidth=0.9)
    ax[1].set_ylabel("P(high-vol)"); ax[1].set_ylim(0, 1)
    ax[0].legend(loc="upper left")
    p = fig_dir / "fig9_regimes.png"
    _finish(fig, p, "Two-state regimes (smoothed, full-sample: not real-time labels)"); made.append(p)

    # 4. Returns vs in-sample GARCH 99% VaR
    from risk1.garch import std_t_var_es
    g = summary["garch"]
    q99, _ = std_t_var_es(g["nu"], 0.99)
    var99 = -g["mu"] / 100 + s.garch_sigma * q99
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.plot(s.index, -s.log_ret * 100, color="#9cc3ef", linewidth=0.6, label="Daily log loss")
    ax.plot(s.index, var99 * 100, color=INK, linewidth=1.1, label="GARCH-t 99% VaR")
    exc = -s.log_ret > var99
    ax.scatter(s.index[exc], -s.log_ret[exc] * 100, s=14, color=ES_C, zorder=3,
               label=f"exceedances ({int(exc.sum())} of {len(s)})")
    ax.set_ylabel("Loss (%)"); ax.legend(loc="upper right")
    p = fig_dir / "fig10_garch_var_insample.png"
    _finish(fig, p, "In-sample GARCH-t 99% VaR (full-sample parameters; Phase 4 tests out of sample)"); made.append(p)
    summary["garch"]["insample_exceed_99"] = {"n": int(exc.sum()), "of": int(len(s)), "expected": 0.01 * len(s)}
    return made


def write_report(summary: dict, out: Path) -> Path:
    s = summary
    pct = lambda v: f"{v:.2%}"  # noqa: E731
    L = ["# Models report (Phase 3)", "",
         f"Generated {s['generated_utc']}. Data status: {s['data_status']}. Sample {s['sample']['first']} to "
         f"{s['sample']['last']} ({s['sample']['n']} returns). Seed {s['seed']}, {s['mc_paths']:,} Monte Carlo paths.",
         "", "VaR and ES are positive one-day losses. 'Log' = log loss; 'simple' = fraction of portfolio value. "
         "Conditional methods are forecasts for the next trading day after the last date.", "",
         "## One-day VaR and ES", "",
         "| Method | Type | Conf | VaR (log) | ES (log) | VaR (simple) | ES (simple) | Check |",
         "|---|---|---:|---:|---:|---:|---:|---|"]
    for d in s["var_es"]:
        if d.get("var_log_closed") is not None:
            chk = f"closed form {pct(d['var_log_closed'])} / {pct(d['es_log_closed'])}"
        elif d.get("var_log_mc") is not None:
            chk = f"MC {pct(d['var_log_mc'])} / {pct(d['es_log_mc'])}"
        elif d["method"] == "historical":
            chk = f"{int(d['n_tail'])} tail obs"
        else:
            chk = f"sigma next {d['sigma_next'] * np.sqrt(252):.1%} ann."
        es_s = "-" if d.get("es_simple") is None else pct(d["es_simple"])
        L.append(f"| {METHOD_LABELS[d['method']]} | {d['type']} | {d['conf']:.0%} | {pct(d['var_log'])} | "
                 f"{pct(d['es_log'])} | {pct(d['var_simple'])} | {es_s} | {chk} |")
    gv = s["gaussian_vs_historical_99"]
    mn = s["mc_noise_student_t_es99"]
    L += ["", f"Monte Carlo noise: across 100 other seeds the Student-t 99% ES (10,000 paths) averages "
          f"{pct(mn['mean_over_100_seeds'])} with standard deviation {pct(mn['sd_over_100_seeds'])}; the closed form is the "
          f"more precise figure when the fitted df is low."]
    L += ["", f"At 99%, Gaussian VaR is {gv['var_ratio']:.2f}x and Gaussian ES {gv['es_ratio']:.2f}x the historical values.", ""]
    g = s["garch"]
    L += ["## GARCH(1,1)-t (returns in percent)", "", "| Parameter | Estimate | Std. error |", "|---|---:|---:|"]
    for k in ("mu", "omega", "alpha", "beta", "nu"):
        L.append(f"| {k} | {g[k]:.4f} | {g['se'][k]:.4f} |")
    L += ["", f"Persistence alpha+beta = {g['persistence']:.4f}; half-life {g['half_life_days']:.1f} trading days; "
          f"unconditional vol {g['uncond_vol_ann']:.1%}; next-day conditional vol {g['sigma_next_ann']:.1%} (annualised). "
          f"Log-likelihood {g['loglik']:.1f}; converged: {g['converged']}. In-sample 99% exceedances: "
          f"{g['insample_exceed_99']['n']} of {g['insample_exceed_99']['of']} (expected {g['insample_exceed_99']['expected']:.1f}).", ""]
    m = s["regimes"]
    L += ["## Two-state Markov switching", "", "| | Low-vol state | High-vol state |", "|---|---:|---:|",
          f"| Mean (daily) | {m['mu_daily'][0]:.4%} | {m['mu_daily'][1]:.4%} |",
          f"| Vol (annualised) | {m['vol_ann'][0]:.1%} | {m['vol_ann'][1]:.1%} |",
          f"| Stay probability | {m['P'][0][0]:.4f} | {m['P'][1][1]:.4f} |",
          f"| Expected duration (days) | {m['expected_duration_days'][0]:.1f} | {m['expected_duration_days'][1]:.1f} |",
          f"| Long-run share of time | {m['stationary_share'][0]:.1%} | {m['stationary_share'][1]:.1%} |"]
    for a in s["conf_levels"]:
        lo, hi = m["regime_var_es"][f"low_{a}"], m["regime_var_es"][f"high_{a}"]
        L.append(f"| {a:.0%} VaR / ES (log) | {pct(lo['var_log'])} / {pct(lo['es_log'])} | {pct(hi['var_log'])} / {pct(hi['es_log'])} |")
    L += ["", f"Filtered P(high) on the last date {m['filtered_high_last']:.1%}; next-day P(high) {m['next_day_prob_high']:.1%}. "
          f"Days classed high-vol by smoothed probability: {m['share_days_smoothed_high']:.1%}. "
          f"Share of historical-99%-VaR exceedances falling in the high-vol state: {m['exceedance_share_in_high_regime']:.0%}. "
          f"Regime labels use the full sample and are not available in real time.", "",
          "## Figures", ""] + [f"![{f}](figures/{f})" for f in s.get("figures", [])]
    path = out / "models_report.md"
    path.write_text("\n".join(L) + "\n")
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Project 1 models")
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    ap.add_argument("--out", type=Path, default=REPORTS_DIR / "models")
    args = ap.parse_args(argv)
    if not args.db.exists():
        print(f"ERROR: database {args.db} not found; run `make data` first.", file=sys.stderr)
        return 2
    con = dbm.connect(args.db)
    try:
        r = dbm.load_returns(con, PORTFOLIO_SYMBOL)
        p = dbm.query(con, "SELECT date, close FROM prices WHERE symbol=? AND is_filled=0 ORDER BY date", [PORTFOLIO_SYMBOL])
    except LookupError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    finally:
        con.close()
    px = pd.Series(p["close"].to_numpy(), index=pd.to_datetime(p["date"]))
    try:
        summary, tables = run_models(r)
        if not summary["garch"]["converged"] or not summary["regimes"]["converged"]:
            raise RuntimeError("an estimator did not converge")
        args.out.mkdir(parents=True, exist_ok=True)
        figs = make_figures(summary, tables, px, args.out / "figures")
        summary["figures"] = [f.name for f in figs]
        for name, t in tables.items():
            t.to_csv(args.out / f"{name}.csv", index=name == "conditional_series")
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
        report = write_report(summary, args.out)
    except (ValueError, RuntimeError, FloatingPointError) as exc:
        print(f"ESTIMATION ERROR: {exc}", file=sys.stderr)
        return 3
    print(f"OK: {report}, {len(figs)} figures")
    return 0


if __name__ == "__main__":
    sys.exit(main())
