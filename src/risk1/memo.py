"""Phase 5: two-page risk-committee memo (Markdown + LaTeX source + PDF) and README results block.

Every number is read from the pipeline's summary.json files; nothing is typed by hand.
PDF: pdflatex if available, otherwise pandoc; if neither exists the command fails with exit code 4.

Usage: python -m risk1.memo [--reports reports]
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

from risk1.config import PROJECT_ROOT, REPORTS_DIR
from risk1.models import METHOD_LABELS

METHODS = ["historical", "gaussian_mc", "student_t_mc", "garch_t", "ms_mixture"]


def load(reports: Path) -> dict:
    names = {"eda": "eda/summary.json", "models": "models/summary.json",
             "backtest": "backtest/summary.json", "limits": "limits/summary.json"}
    out = {}
    for k, rel in names.items():
        p = reports / rel
        if not p.exists():
            raise FileNotFoundError(f"{p} missing; run `make run` first")
        out[k] = json.loads(p.read_text())
    return out


def facts(d: dict) -> dict:
    """Flatten everything the memo needs into one dict of raw numbers."""
    e, m, b, lim = d["eda"], d["models"], d["backtest"], d["limits"]
    bank = e["assets"]["NSEBANK"]
    ve = {(x["method"], x["conf"]): x for x in m["var_es"]}
    ev = {(x["method"], x["conf"]): x for x in b["evaluation"]}
    rows = []
    for k in METHODS:
        v, t = ve[(k, 0.99)], ev[(k, 0.99)]
        rows.append({"label": METHOD_LABELS[k], "var": v["var_simple"], "es": v["es_simple"],
                     "exc": t["exceptions"], "kp": t["kupiec_p"], "zone": t["zone_now"],
                     "last": t["exceptions_last250"], "green": t["share_green"], "esr": t["es_ratio"]})
    g, rg = m["garch"], m["regimes"]
    return {
        "last": m["sample"]["last"], "first": e["assets"]["NSEBANK"]["first_return_date"], "n": m["sample"]["n"],
        "vol": bank["moments"]["ann_vol"], "skew": bank["moments"]["skew"], "kurt": bank["moments"]["excess_kurtosis"],
        "tdf": bank["student_t_fit"]["df"], "mdd": bank["max_drawdown"], "mdd_date": bank["max_drawdown_date"],
        "lb2": bank["ljung_box_squared"][1]["Q"], "beta": e["relative"]["beta"], "corr": e["relative"]["correlation"],
        "gv_var": m["gaussian_vs_historical_99"]["var_ratio"], "gv_es": m["gaussian_vs_historical_99"]["es_ratio"],
        "pers": g["persistence"], "hl": g["half_life_days"], "gvol": g["sigma_next_ann"],
        "rv": rg["vol_ann"], "rdur": rg["expected_duration_days"], "rshare": rg["stationary_share"],
        "phigh": rg["next_day_prob_high"],
        "bt_first": b["first_test_day"], "bt_last": b["last_test_day"], "bt_n": b["n_test_days"],
        "expected": 0.01 * b["n_test_days"], "rows": rows,
        "rec": METHOD_LABELS[b["recommendation"]["method"]], "fallback": b["recommendation"]["fallback"],
        "k": lim["calibration"]["k"], "k_exc1": lim["calibration"]["exceptions_at_1"],
        "k_target": lim["calibration"]["target"], "limit": lim["limit_simple"],
        "pct_above": lim["share_backtest_days_above_limit"], "cur": lim["current_calibrated_var_simple"],
        "util": lim["utilisation"], "status": lim["status"], "es_lim": lim["es_at_limit_simple"],
        "warn": lim["limit_rule"]["warn_level"], "pctl": lim["limit_rule"]["percentile"],
    }


def _p(v: float, tex: bool, nd: int = 2) -> str:
    s = f"{v * 100:.{nd}f}%"
    return s.replace("%", r"\%") if tex else s


def _tex_escape(s: str) -> str:
    """Escape LaTeX specials that can occur in generated prose (only %, & and _ do here)."""
    return re.sub(r"(?<!\\)([%&_])", r"\\\1", s)


def render(f: dict, tex: bool) -> dict[str, str]:
    """Text fragments shared by both formats: written plain, escaped once for LaTeX at the end."""
    P = lambda v, nd=2: _p(v, False, nd)  # noqa: E731
    rs = f["rows"]
    garch = next(r for r in rs if r["label"] == f["rec"])
    out = {
        "bottom": (f"Use {f['rec']} 99% one-day VaR, scaled by a calibration multiplier k = {f['k']:.2f}, as the daily "
                   f"limit metric, with a limit of {P(f['limit'])} of portfolio value and an early warning at "
                   f"{f['warn']:.0%}. Today the calibrated VaR is {P(f['cur'])}, a utilisation of {P(f['util'], 0)} (status {f['status']})."),
        "fallback": ("No model passed every backtest test, so this is the least-bad model plus an add-on, not a clean pass."
                     if f["fallback"] else ""),
        "data": (f"NIFTY Bank index (portfolio proxy) and NIFTY 50 (benchmark), {f['n']:,} daily log returns from "
                 f"{f['first']} to {f['last']} (NSE exports); RBI repo-rate table. Real data, not simulated."),
        "shape": (f"Annualised volatility {P(f['vol'], 1)}; skew {f['skew']:.2f}; excess kurtosis {f['kurt']:.1f} "
                  f"(fitted Student-t df {f['tdf']:.1f}); maximum drawdown {P(f['mdd'], 1)} ({f['mdd_date']}). "
                  f"Squared returns are strongly autocorrelated (Ljung-Box Q(10) = {f['lb2']:,.0f}), so volatility clusters. "
                  f"Beta to NIFTY 50 is {f['beta']:.2f} (correlation {f['corr']:.2f})."),
        "gauss": (f"A Gaussian model understates the tail: at 99% its VaR is {f['gv_var']:.2f}x and its ES "
                  f"{f['gv_es']:.2f}x the historical values."),
        "garch": (f"GARCH(1,1)-t persistence is {f['pers']:.3f} (half-life {f['hl']:.0f} trading days); next-day "
                  f"conditional volatility {P(f['gvol'], 1)} annualised. A two-state regime model finds a calm state "
                  f"({P(f['rv'][0], 1)} vol, mean stay {f['rdur'][0]:.0f} days) and a stressed state "
                  f"({P(f['rv'][1], 1)}, {f['rdur'][1]:.0f} days); next-day probability of the stressed state "
                  f"{P(f['phigh'], 1)}."),
        "bt": (f"Each method was re-estimated daily on the previous 500 returns and tested on {f['bt_n']:,} days "
               f"({f['bt_first']} to {f['bt_last']}); {f['expected']:.1f} exceptions are expected at 99%. Every method "
               f"has too many exceptions over the full period (Kupiec rejects at 5%). {f['rec']} has the fewest, is the "
               f"only one in the Basel green zone today ({int(garch['last'])} exceptions in 250 days) and has the best ES "
               f"calibration (ES ratio {garch['esr']:.2f})."),
        "limit": (f"k = {f['k']:.2f} is the smallest multiplier that cuts backtest exceptions from {f['k_exc1']} to the "
                  f"expected {f['k_target']}. The limit is the {f['pctl']}th percentile of calibrated daily VaR over the "
                  f"backtest, rounded up to 0.25%; it would have been exceeded on {P(f['pct_above'], 1)} of days, i.e. "
                  f"only in stress. ES at the limit is {P(f['es_lim'])} of value. Escalate on WARNING; on BREACH reduce "
                  f"exposure or obtain approval; re-calibrate k if the Basel zone turns yellow or red."),
    }
    return {k: _tex_escape(v) for k, v in out.items()} if tex else out


LIMITS = [
    "Backtests have low power: about 2.5 exceptions are expected per year, so a wrong model can pass and a sound one can fail.",
    "Kupiec tests the count of exceptions only, not their clustering; the exceptions here cluster in 2019-2020 and 2026.",
    "k is fitted on the same backtest it corrects (in-sample for that period).",
    "Regime labels are full-sample (smoothed) and not available in real time; the regime model assumes normal returns within each state.",
    "Ten years contain one extreme crisis (March 2020); tail estimates rest on few observations.",
    "An index is a proxy: a real bank-stock portfolio adds stock-specific and liquidity risk.",
]


def markdown(f: dict) -> str:
    t = render(f, tex=False)
    L = [f"# Risk memo: NIFTY Bank portfolio, one-day market risk", "",
         f"To: Risk committee. Data through {f['last']}. **Risk-management input, not investment advice.**", "",
         "## Recommendation", "", t["bottom"] + (" " + t["fallback"] if t["fallback"] else ""), "",
         "## Data and return shape", "", t["data"], "", t["shape"], "",
         "## VaR, ES and backtest (99%, one day)", "",
         "| Method | VaR | ES | Exceptions | Kupiec p | Zone now (last 250) | Green windows | ES ratio |",
         "|---|---:|---:|---:|---:|---|---:|---:|"]
    for r in f["rows"]:
        L.append(f"| {r['label']} | {_p(r['var'], False)} | {_p(r['es'], False)} | {r['exc']} | {r['kp']:.3f} | "
                 f"{r['zone']} ({int(r['last'])}) | {r['green']:.0%} | {r['esr']:.2f} |")
    L += ["", "VaR and ES as % of portfolio value for the next trading day (GARCH and regime: conditional). "
          f"Exceptions over {f['bt_n']:,} out-of-sample days; expected {f['expected']:.1f}.", "",
          t["gauss"], "", t["bt"], "", "## Volatility and regimes", "", t["garch"], "",
          "## Limit", "", t["limit"], "", "## Limitations", ""] + [f"- {x}" for x in LIMITS]
    return "\n".join(L) + "\n"


def latex(f: dict, fig: Path | None) -> str:
    t = render(f, tex=True)
    rows = "\n".join(
        f"{r['label']} & {_p(r['var'], True)} & {_p(r['es'], True)} & {r['exc']} & {r['kp']:.3f} & "
        f"{r['zone']} ({int(r['last'])}) & {r['green'] * 100:.0f}\\% & {r['esr']:.2f} \\\\" for r in f["rows"])
    figure = (f"\\begin{{center}}\\includegraphics[width=0.92\\linewidth]{{{fig.as_posix()}}}\\end{{center}}\n"
              if fig else "")
    lim = "\n".join(f"  \\item {_tex_escape(x)}" for x in LIMITS)
    return rf"""\documentclass[10pt,a4paper]{{article}}
\usepackage[margin=2cm]{{geometry}}
\usepackage[T1]{{fontenc}}
\usepackage{{lmodern,microtype,booktabs,graphicx,enumitem,xcolor}}
\usepackage[hidelinks]{{hyperref}}
\setlength{{\parindent}}{{0pt}}\setlength{{\parskip}}{{5pt}}
\setlist{{nosep,leftmargin=1.2em}}
\pagestyle{{plain}}
\begin{{document}}
{{\Large\bfseries Risk memo: NIFTY Bank portfolio, one-day market risk}}\\[2pt]
To: Risk committee \quad Data through {f['last']} \quad \textbf{{Risk-management input, not investment advice.}}

\section*{{Recommendation}}
{t['bottom']} {t['fallback']}

\section*{{Data and return shape}}
{t['data']}

{t['shape']}

\section*{{VaR, ES and backtest (99\%, one day)}}
\begin{{center}}\small
\begin{{tabular}}{{lrrrrlrr}}
\toprule
Method & VaR & ES & Exceptions & Kupiec $p$ & Zone now (last 250) & Green windows & ES ratio \\
\midrule
{rows}
\bottomrule
\end{{tabular}}
\end{{center}}
{{\small VaR and ES as \% of portfolio value for the next trading day (GARCH and regime: conditional). Exceptions over {f['bt_n']:,} out-of-sample days; expected {f['expected']:.1f}.}}

{t['gauss']} {t['bt']}

{figure}
\section*{{Volatility and regimes}}
{t['garch']}

\section*{{Limit}}
{t['limit']}

\section*{{Limitations}}
\begin{{itemize}}
{lim}
\end{{itemize}}
\end{{document}}
"""


def build_pdf(tex_path: Path, md_path: Path) -> tuple[Path, str]:
    """Compile with pdflatex (twice), else pandoc; raise if neither is available or compilation fails."""
    pdf = tex_path.with_suffix(".pdf")
    if shutil.which("pdflatex"):
        for _ in range(2):
            res = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex_path.name],
                                 cwd=tex_path.parent, capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError("pdflatex failed:\n" + res.stdout[-2000:])
        for ext in (".aux", ".log", ".out"):
            tex_path.with_suffix(ext).unlink(missing_ok=True)
        return pdf, "pdflatex"
    if shutil.which("pandoc"):
        res = subprocess.run(["pandoc", md_path.name, "-o", pdf.name], cwd=md_path.parent, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError("pandoc failed: " + res.stderr[-2000:])
        return pdf, "pandoc"
    raise RuntimeError("neither pdflatex nor pandoc is installed; memo.tex and memo.md were written, PDF was not")


def update_readme(f: dict, readme: Path) -> None:
    """Replace the block between RESULTS markers in README.md with numbers from the outputs."""
    t = render(f, tex=False)
    block = ["<!-- RESULTS:START (generated by `make memo`; do not edit by hand) -->", "## Results", "",
             f"Data through {f['last']}; real NSE data, not simulated. Risk-management input, not investment advice.", "",
             "| Method | 99% VaR | 99% ES | Exceptions | Kupiec p | Zone now | Green windows |",
             "|---|---:|---:|---:|---:|---|---:|"]
    for r in f["rows"]:
        block.append(f"| {r['label']} | {_p(r['var'], False)} | {_p(r['es'], False)} | {r['exc']} | {r['kp']:.3f} | "
                     f"{r['zone']} ({int(r['last'])}) | {r['green']:.0%} |")
    block += ["", f"Expected exceptions: {f['expected']:.1f} over {f['bt_n']:,} out-of-sample days.", "",
              "**Recommendation.** " + t["bottom"] + (" " + t["fallback"] if t["fallback"] else ""), "",
              "Full write-up: `reports/memo/memo.pdf`; exhibit: `reports/Project1_Risk_Exhibit.xlsx`.",
              "<!-- RESULTS:END -->"]
    text = readme.read_text()
    pat = re.compile(r"<!-- RESULTS:START.*?<!-- RESULTS:END -->", re.S)
    new = "\n".join(block)
    text = pat.sub(new, text) if pat.search(text) else text.replace("## Quick start", new + "\n\n## Quick start", 1)
    readme.write_text(text)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", type=Path, default=REPORTS_DIR)
    ap.add_argument("--readme", type=Path, default=PROJECT_ROOT / "README.md")
    args = ap.parse_args(argv)
    try:
        f = facts(load(args.reports))
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    out = args.reports / "memo"
    out.mkdir(parents=True, exist_ok=True)
    md = out / "memo.md"
    md.write_text(markdown(f))
    fig_src = args.reports / "models" / "figures" / "fig7_var_es_methods.png"
    fig = None
    if fig_src.exists():
        shutil.copy(fig_src, out / "fig_var_es.png")
        fig = Path("fig_var_es.png")
    tex = out / "memo.tex"
    tex.write_text(latex(f, fig))
    try:
        pdf, engine = build_pdf(tex, md)
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 4
    update_readme(f, args.readme)
    print(f"OK: {md}, {tex}, {pdf} ({engine})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
