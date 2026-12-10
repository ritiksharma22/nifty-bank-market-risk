"""Phase 2 entry point: exploratory analysis of returns, volatility, drawdowns and the repo rate.

Reads only from the database built by Phase 1 and writes:
  reports/eda/summary.json      every number quoted anywhere downstream
  reports/eda/*.csv             tables (moments, Ljung-Box, drawdowns, rolling vol)
  reports/eda/figures/*.png     figures
  reports/eda/eda_report.md     narrative generated from summary.json

Usage: python -m risk1.eda [--db data/risk.db] [--out reports/eda]
Exit codes: 0 ok, 2 missing database or required series, 3 data problem.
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
from matplotlib.ticker import FuncFormatter, MaxNLocator, MultipleLocator, PercentFormatter  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from risk1 import db as dbm  # noqa: E402
from risk1.config import BENCHMARK_SYMBOL, DEFAULT_DB, PORTFOLIO_SYMBOL, REPORTS_DIR  # noqa: E402
from risk1.stats_tools import (acf, beta_and_te, describe_returns, drawdown,  # noqa: E402
                               drawdown_episodes, fit_student_t, ljung_box, robust_t_fit,
                               rolling_vol)

# Chart styling: validated categorical pair + neutral chrome (one y-axis per panel, never dual).
COLORS = {PORTFOLIO_SYMBOL: "#257de0", BENCHMARK_SYMBOL: "#f47230"}
NAMES = {PORTFOLIO_SYMBOL: "NIFTY Bank", BENCHMARK_SYMBOL: "NIFTY 50"}
INK, INK2, GRID, REF = "#191919", "#666666", "#e7e7e7", "#8a8a8a"
LB_LAGS = [5, 10, 20]
ACF_LAGS = 20
SOURCE_NOTE = "Source: NSE index history; RBI policy rates. Real data, not simulated."


def _style() -> None:
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 150, "font.size": 9, "axes.titlesize": 10,
        "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
        "axes.spines.right": False, "axes.axisbelow": True, "lines.linewidth": 1.4, "legend.frameon": False,
        "text.color": INK, "axes.titlecolor": INK, "axes.titlelocation": "left",
    })


def _finish(fig, path: Path, title: str) -> None:
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK)
    fig.text(0.01, 0.005, SOURCE_NOTE, fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(path)
    plt.close(fig)


def load_inputs(con) -> tuple[dict[str, pd.Series], dict[str, pd.Series], pd.DataFrame, pd.DataFrame]:
    """Returns, real close prices, quality flags and repo table from the DB."""
    rets, px = {}, {}
    for sym in (PORTFOLIO_SYMBOL, BENCHMARK_SYMBOL):
        try:
            rets[sym] = dbm.load_returns(con, sym)
        except LookupError:
            if sym == PORTFOLIO_SYMBOL:
                raise
            print(f"WARNING: {sym} not in database; benchmark analysis skipped.", file=sys.stderr)
            continue
        p = dbm.query(con, "SELECT date, close FROM prices WHERE symbol=? AND is_filled=0 ORDER BY date", [sym])
        px[sym] = pd.Series(p["close"].to_numpy(), index=pd.to_datetime(p["date"]), name=sym)
    flags = dbm.query(con, "SELECT symbol, date, flag FROM quality_flags")
    flags["date"] = pd.to_datetime(flags["date"])
    repo = dbm.query(con, "SELECT effective_date, repo_rate_pct FROM repo_rate ORDER BY effective_date")
    repo["effective_date"] = pd.to_datetime(repo["effective_date"])
    return rets, px, flags, repo


def repo_asof(dates: pd.DatetimeIndex, repo: pd.DataFrame) -> pd.Series:
    """Repo rate in effect on each date: the latest change with effective_date <= date.

    This is the definition of a step-function policy rate, not a forward-fill of missing data.
    """
    left = pd.DataFrame({"date": dates.sort_values()})
    m = pd.merge_asof(left, repo.rename(columns={"effective_date": "date"}), on="date", direction="backward")
    if m["repo_rate_pct"].isna().any():
        raise ValueError("repo_asof: price dates precede the first repo observation")
    return pd.Series(m["repo_rate_pct"].to_numpy(), index=m["date"], name="repo_rate_pct")


def analyse(rets, px, flags, repo) -> tuple[dict, dict[str, pd.DataFrame]]:
    """All EDA numbers (dict, JSON-serialisable) and tables."""
    summary: dict = {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                     "data_status": "real NSE/RBI data, not simulated", "assets": {}}
    tables: dict[str, pd.DataFrame] = {}
    mom_rows, lb_rows, dd_rows = [], [], []
    for sym, r in rets.items():
        out = flags[(flags.symbol == sym) & (flags.flag == "outlier_10sigma")]["date"]
        d_all = describe_returns(r)
        d_ex = describe_returns(r[~r.index.isin(out)])
        tfit = fit_student_t(r)
        lb_r, lb_r2 = ljung_box(r, LB_LAGS), ljung_box(r ** 2, LB_LAGS)
        rv21, rv63 = rolling_vol(r, 21), rolling_vol(r, 63)
        eps = drawdown_episodes(px[sym], top=5)
        dd = drawdown(px[sym])
        summary["assets"][sym] = {
            "name": NAMES[sym], "first_return_date": str(r.index[0].date()),
            "last_return_date": str(r.index[-1].date()),
            "moments": d_all, "moments_ex_10sigma_outliers": d_ex,
            "n_10sigma_outliers": int(len(out)),
            "student_t_fit": tfit,
            "ljung_box_returns": lb_r.to_dict("records"),
            "ljung_box_squared": lb_r2.to_dict("records"),
            "acf_returns_lag1": float(acf(r, 1)[1]), "acf_squared_lag1": float(acf(r ** 2, 1)[1]),
            "rolling_vol_21d": {"min": float(rv21.min()), "median": float(rv21.median()),
                                "max": float(rv21.max()), "max_date": str(rv21.idxmax().date()),
                                "last": float(rv21.dropna().iloc[-1])},
            "rolling_vol_63d": {"min": float(rv63.min()), "median": float(rv63.median()),
                                "max": float(rv63.max()), "max_date": str(rv63.idxmax().date()),
                                "last": float(rv63.dropna().iloc[-1])},
            "max_drawdown": float(dd.min()), "max_drawdown_date": str(dd.idxmin().date()),
            "current_drawdown": float(dd.iloc[-1]),
            "drawdown_episodes": [{k: (str(v.date()) if isinstance(v, pd.Timestamp) else
                                       (None if pd.isna(v) else v)) for k, v in e.items()}
                                  for e in eps.to_dict("records")],
        }
        mom_rows += [{"symbol": sym, "sample": "all", **d_all}, {"symbol": sym, "sample": "ex_10sigma", **d_ex}]
        lb_rows += [{"symbol": sym, "series": "r", **x} for x in lb_r.to_dict("records")]
        lb_rows += [{"symbol": sym, "series": "r^2", **x} for x in lb_r2.to_dict("records")]
        dd_rows += [{"symbol": sym, **x} for x in eps.to_dict("records")]
        tables[f"rolling_vol_{sym}"] = pd.DataFrame({"log_ret": r, "vol_21d": rv21, "vol_63d": rv63})
    tables["moments"] = pd.DataFrame(mom_rows)
    tables["ljung_box"] = pd.DataFrame(lb_rows)
    tables["drawdown_episodes"] = pd.DataFrame(dd_rows)

    if BENCHMARK_SYMBOL in rets:
        summary["relative"] = beta_and_te(rets[PORTFOLIO_SYMBOL], rets[BENCHMARK_SYMBOL])

    if len(repo):
        r = rets[PORTFOLIO_SYMBOL]
        ra = repo_asof(r.index, repo)
        changes = repo[(repo.effective_date > r.index[0]) & (repo.effective_date <= r.index[-1])].copy()
        changes["prev"] = changes["repo_rate_pct"].shift()
        first_prev = repo[repo.effective_date <= r.index[0]]["repo_rate_pct"].iloc[-1]
        changes.loc[changes.index[0], "prev"] = first_prev
        changes = changes[changes["repo_rate_pct"] != changes["prev"]]   # drop restatements
        summary["repo"] = {"loaded": True, "rate_at_start": float(ra.iloc[0]), "rate_at_end": float(ra.iloc[-1]),
                           "min": float(ra.min()), "max": float(ra.max()),
                           "n_changes_in_window": int(len(changes)),
                           "n_hikes": int((changes.repo_rate_pct > changes.prev).sum()),
                           "n_cuts": int((changes.repo_rate_pct < changes.prev).sum())}
        tables["repo_in_effect"] = ra.to_frame()
    else:
        print("WARNING: repo-rate table empty; repo overlay skipped.", file=sys.stderr)
        summary["repo"] = {"loaded": False}
    return summary, tables


def make_figures(rets, px, flags, repo, tables, fig_dir: Path) -> list[Path]:
    """Six static figures for the report, memo and handbook."""
    _style()
    fig_dir.mkdir(parents=True, exist_ok=True)
    made = []
    syms = list(rets)

    # 1. Indexed level and drawdown (same units in each panel)
    fig, ax = plt.subplots(2, 1, figsize=(8, 5.2), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    for s in syms:
        ax[0].plot(px[s] / px[s].iloc[0] * 100, color=COLORS[s], label=NAMES[s])
        ax[1].plot(drawdown(px[s]) * 100, color=COLORS[s], label=NAMES[s])
    ax[0].set_ylabel("Index level (start = 100)"); ax[0].legend(loc="upper left")
    ax[1].set_ylabel("Drawdown from peak (%)")
    p = fig_dir / "fig1_level_drawdown.png"; _finish(fig, p, "Index level and drawdown, Dec 2016 - Dec 2026"); made.append(p)

    # 2. Daily log returns, small multiples, outliers marked
    fig, ax = plt.subplots(len(syms), 1, figsize=(8, 2.4 * len(syms)), sharex=True, sharey=True, squeeze=False)
    for a, s in zip(ax[:, 0], syms):
        r = rets[s] * 100
        a.plot(r, color=COLORS[s], linewidth=0.6)
        o = flags[(flags.symbol == s) & (flags.flag == "outlier_10sigma")]["date"]
        o = o[o.isin(r.index)]
        a.scatter(o, r.loc[o], s=30, facecolors="none", edgecolors=INK, linewidths=1.2, zorder=3,
                  label="flagged > 10 sigma (kept)")
        a.set_title(NAMES[s]); a.set_ylabel("Log return (%)")
        if len(o):
            a.legend(loc="lower right")
    p = fig_dir / "fig2_returns.png"; _finish(fig, p, "Daily log returns"); made.append(p)

    # 3. Rolling volatility 21d and 63d
    fig, ax = plt.subplots(2, 1, figsize=(8, 5), sharex=True, sharey=True)
    for a, w in zip(ax, (21, 63)):
        for s in syms:
            a.plot(tables[f"rolling_vol_{s}"][f"vol_{w}d"] * 100, color=COLORS[s], label=NAMES[s])
        a.set_title(f"{w}-day window"); a.set_ylabel("Annualised vol (%)")
    ax[0].legend(loc="upper left")
    p = fig_dir / "fig3_rolling_vol.png"; _finish(fig, p, "Rolling realised volatility (window ends on the date shown)"); made.append(p)

    # 4. Distribution and QQ for the portfolio
    r = rets[PORTFOLIO_SYMBOL].to_numpy()
    mu, sd = r.mean(), r.std(ddof=1)
    tf = robust_t_fit(r)
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.6))
    grid = np.linspace(-0.08, 0.08, 400)
    ax[0].hist(r, bins=120, range=(-0.08, 0.08), density=True, color=COLORS[PORTFOLIO_SYMBOL], alpha=0.55,
               label="NIFTY Bank returns")
    ax[0].plot(grid, stats.norm.pdf(grid, mu, sd), color=INK, linestyle="--", label="Normal (same mean, sd)")
    ax[0].plot(grid, stats.t.pdf(grid, *tf), color=INK, label=f"Student-t (df={tf[0]:.1f})")
    ax[0].set_xlabel("Daily log return"); ax[0].xaxis.set_major_locator(MultipleLocator(0.02)); ax[0].xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0)); ax[0].set_ylabel("Density"); ax[0].legend(fontsize=7)
    ax[0].set_title("Histogram (axis clipped at ±8%)")
    z = np.sort((r - mu) / sd)
    q = stats.norm.ppf((np.arange(1, len(z) + 1) - 0.5) / len(z))
    ax[1].scatter(q, z, s=6, color=COLORS[PORTFOLIO_SYMBOL])
    lim = max(abs(z).max(), abs(q).max())
    ax[1].plot([-lim, lim], [-lim, lim], color=INK, linestyle="--", linewidth=1)
    ax[1].set_xlabel("Normal quantile"); ax[1].set_ylabel("Standardised return"); ax[1].set_title("QQ plot vs Normal")
    p = fig_dir / "fig4_distribution_qq.png"; _finish(fig, p, "NIFTY Bank return distribution"); made.append(p)

    # 5. ACF of r and r^2 for the portfolio
    rr = rets[PORTFOLIO_SYMBOL]
    band = 1.96 / np.sqrt(len(rr))
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True)
    for a, x, t in zip(ax, (rr, rr ** 2), ("Returns r", "Squared returns r²")):
        rho = acf(x, ACF_LAGS)[1:]
        a.bar(np.arange(1, ACF_LAGS + 1), rho, width=0.6, color=COLORS[PORTFOLIO_SYMBOL])
        a.axhspan(-band, band, color=GRID, zorder=0, label="±1.96/√n")
        a.axhline(0, color=INK2, linewidth=0.8)
        a.set_title(t); a.set_xlabel("Lag (trading days)")
        a.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax[0].set_ylabel("Autocorrelation"); ax[0].legend(loc="upper right")
    p = fig_dir / "fig5_acf.png"; _finish(fig, p, "NIFTY Bank autocorrelation, lags 1-20"); made.append(p)

    # 6. Repo overlay: stacked panels sharing the date axis (no dual y-axis)
    if "repo_in_effect" in tables:
        ra = tables["repo_in_effect"]["repo_rate_pct"]
        fig, ax = plt.subplots(3, 1, figsize=(8, 6.4), sharex=True, gridspec_kw={"height_ratios": [2, 2, 1.4]})
        ax[0].plot(px[PORTFOLIO_SYMBOL], color=COLORS[PORTFOLIO_SYMBOL]); ax[0].set_yscale("log")
        ax[0].set_ylabel("NIFTY Bank (log scale)")
        ax[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax[0].yaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}" if str(int(v))[0] in "246" else ""))
        ax[1].plot(tables[f"rolling_vol_{PORTFOLIO_SYMBOL}"]["vol_63d"] * 100, color=COLORS[PORTFOLIO_SYMBOL])
        ax[1].set_ylabel("63-day vol (%)")
        ax[2].step(ra.index, ra.to_numpy(), where="post", color=INK)
        ax[2].set_ylabel("Repo rate (%)")
        p = fig_dir / "fig6_repo_overlay.png"; _finish(fig, p, "NIFTY Bank, volatility and RBI repo rate"); made.append(p)
    return made


def _p(v: float) -> str:
    """p-value text; values that underflow double precision print as < 1e-300."""
    return "< 1e-300" if v < 1e-300 else f"{v:.1e}"


def write_report(summary: dict, out: Path) -> Path:
    """Markdown EDA report. Every number is formatted from summary.json."""
    s = summary
    L = ["# EDA report (Phase 2)", "", f"Generated {s['generated_utc']} from `data/risk.db`. Data status: {s['data_status']}.", ""]
    L += ["## Return moments", "", "| Series | Sample | n | Ann. vol | Skew | Excess kurtosis | Min | Max | JB p-value |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for sym, a in s["assets"].items():
        for lab, m in (("all", a["moments"]), ("ex 10σ", a["moments_ex_10sigma_outliers"])):
            L.append(f"| {a['name']} | {lab} | {m['n']} | {m['ann_vol']:.2%} | {m['skew']:.2f} | "
                     f"{m['excess_kurtosis']:.2f} | {m['min']:.2%} | {m['max']:.2%} | {_p(m['jb_pvalue'])} |")
    L += ["", "Fitted Student-t degrees of freedom: " +
          ", ".join(f"{a['name']} {a['student_t_fit']['df']:.2f}" for a in s["assets"].values()) + ".", ""]
    L += ["## Serial dependence (Ljung-Box)", "", "| Series | Tested | Lag | Q | p-value |", "|---|---|---:|---:|---:|"]
    for a in s["assets"].values():
        for lab, key in (("r", "ljung_box_returns"), ("r²", "ljung_box_squared")):
            for x in a[key]:
                L.append(f"| {a['name']} | {lab} | {x['lag']} | {x['Q']:.1f} | {_p(x['pvalue'])} |")
    L += ["", "## Volatility and drawdowns", "", "| Series | 21d vol median | 21d vol max (date) | 63d vol last | Max drawdown (date) | Current drawdown |",
          "|---|---:|---:|---:|---:|---:|"]
    for a in s["assets"].values():
        v, w = a["rolling_vol_21d"], a["rolling_vol_63d"]
        L.append(f"| {a['name']} | {v['median']:.1%} | {v['max']:.1%} ({v['max_date']}) | {w['last']:.1%} | "
                 f"{a['max_drawdown']:.1%} ({a['max_drawdown_date']}) | {a['current_drawdown']:.1%} |")
    for a in s["assets"].values():
        L += ["", f"Top drawdown episodes, {a['name']}:", "", "| Peak | Trough | Recovery | Depth | Days to trough | Days to recover |",
              "|---|---|---|---:|---:|---:|"]
        for e in a["drawdown_episodes"]:
            rec = e["recovery_date"] or "not recovered"
            dr = "-" if e["days_trough_to_recovery"] is None else f"{int(e['days_trough_to_recovery'])}"
            L.append(f"| {e['peak_date']} | {e['trough_date']} | {rec} | {e['depth']:.1%} | {e['days_peak_to_trough']} | {dr} |")
    if "relative" in s:
        rel = s["relative"]
        L += ["", "## Portfolio vs benchmark", "", f"Common days {rel['n_common']}; beta {rel['beta']:.3f}; "
              f"correlation {rel['correlation']:.3f}; annualised tracking error {rel['tracking_error_ann']:.2%}."]
    rp = s["repo"]
    L += ["", "## Repo rate", ""]
    if rp["loaded"]:
        L.append(f"In effect at start {rp['rate_at_start']:.2f}%, at end {rp['rate_at_end']:.2f}% "
                 f"(range {rp['min']:.2f}-{rp['max']:.2f}%); {rp['n_changes_in_window']} changes in the window "
                 f"({rp['n_hikes']} hikes, {rp['n_cuts']} cuts). The overlay is descriptive; no causal claim is made.")
    else:
        L.append("Skipped: repo CSV missing.")
    L += ["", "## Figures", ""] + [f"![{f}](figures/{f})" for f in s.get("figures", [])]
    path = out / "eda_report.md"
    path.write_text("\n".join(L) + "\n")
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Project 1 EDA")
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    ap.add_argument("--out", type=Path, default=REPORTS_DIR / "eda")
    args = ap.parse_args(argv)
    if not args.db.exists():
        print(f"ERROR: database {args.db} not found; run `make data` first.", file=sys.stderr)
        return 2
    con = dbm.connect(args.db)
    try:
        rets, px, flags, repo = load_inputs(con)
    except LookupError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    finally:
        con.close()
    try:
        summary, tables = analyse(rets, px, flags, repo)
        args.out.mkdir(parents=True, exist_ok=True)
        figs = make_figures(rets, px, flags, repo, tables, args.out / "figures")
        summary["figures"] = [f.name for f in figs]
        for name, t in tables.items():
            t.to_csv(args.out / f"{name}.csv", index=name.startswith(("rolling", "repo")))
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
        report = write_report(summary, args.out)
    except ValueError as exc:
        print(f"DATA ERROR: {exc}", file=sys.stderr)
        return 3
    print(f"OK: {report}, {len(figs)} figures")
    return 0


if __name__ == "__main__":
    sys.exit(main())
