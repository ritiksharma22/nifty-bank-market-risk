"""Phase 6: teaching handbook (reports/project_handbook.tex -> .pdf).

The LaTeX body lives in templates/handbook.tex.tmpl with <<name>> placeholders. Every placeholder is
filled from pipeline outputs (summary.json files, the database ingest log, the Excel exhibit itself) or
computed by the project's own functions (worked examples). Unfilled or unused placeholders raise.

Build: pdflatex (two passes, for the table of contents). Fallback when pdflatex is missing (or
RISK1_FORCE_PANDOC=1): pandoc converts the same .tex to PDF via wkhtmltopdf if present, else to a
standalone HTML file; TikZ diagrams are not rendered by pandoc and are replaced by a text diagram.

Usage: python -m risk1.handbook [--reports reports]
Exit codes: 0 ok, 2 missing inputs, 4 no build tool or build failure.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import re
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

from risk1.backtest import MS_REFIT_EVERY, WINDOW, kupiec_pof
from risk1.config import DEFAULT_DB, N_MC_PATHS, PROJECT_ROOT, REPORTS_DIR, SEED
from risk1.memo import _tex_escape, facts, load
from risk1.models import METHOD_LABELS
from risk1.stats_tools import acf, ljung_box
from risk1.var_es import gaussian_closed_form, student_t_closed_form

TEMPLATE = PROJECT_ROOT / "templates" / "handbook.tex.tmpl"


def P(v: float, nd: int = 2) -> str:
    return f"{v * 100:.{nd}f}\\%"


def exhibit_cells(xlsx: Path) -> dict[str, str]:
    """Locate exhibit rows by their labels so the guide never hard-codes row numbers."""
    ws = load_workbook(xlsx)["Exhibit"]
    rows: dict[str, int] = {}
    for row in ws.iter_rows(min_col=1, max_col=1):
        c = row[0]
        if isinstance(c.value, str):
            rows[c.value] = c.row
    def r(label: str) -> int:
        for k, v in rows.items():
            if k.startswith(label):
                return v
        raise KeyError(f"exhibit label not found: {label}")
    a0, b0 = r("A. NEXT-DAY"), r("B. OUT-OF-SAMPLE")
    return {"xl_value": f"B{r('Portfolio value')}", "xl_n": f"B{r('Backtest days')}", "xl_p": f"B{r('VaR tail probability')}",
            "xl_sig": f"B{r('Kupiec significance')}", "xl_a_first": str(a0 + 2), "xl_a_last": str(a0 + 6),
            "xl_b_first": str(b0 + 2), "xl_b_last": str(b0 + 6), "xl_k": f"B{r('Calibration multiplier')}",
            "xl_cur": f"B{r('Current 99% VaR')}", "xl_ratio": f"B{r('ES / VaR ratio')}",
            "xl_calvar": f"B{r('Calibrated VaR (% value)')}", "xl_limit": f"B{r('Limit (% value)')}",
            "xl_warn": f"B{r('Early-warning level')}", "xl_calinr": f"B{r('Calibrated VaR (INR)')}",
            "xl_liminr": f"B{r('Limit (INR)')}", "xl_esinr": f"B{r('ES at the limit')}", "xl_util": f"B{r('Utilisation')}",
            "xl_status": f"B{r('Status')}"}


def ingest_rows(db: Path) -> str:
    con = sqlite3.connect(db)
    rows = con.execute("SELECT symbol, file_name, sha256, n_rows, first_date, last_date FROM ingest_log "
                       "WHERE rowid IN (SELECT MAX(rowid) FROM ingest_log GROUP BY symbol) ORDER BY symbol").fetchall()
    con.close()
    return "\n".join(f"{s} & \\texttt{{{_tex_escape(f)}}} & {n:,} & {a} to {b} \\\\ \n & \\multicolumn{{3}}{{l}}"
                     f"{{\\scriptsize\\texttt{{sha256 {h}}}}} \\\\" for s, f, h, n, a, b in rows)


def versions() -> str:
    out = [f"Python {platform.python_version()}"]
    for m in ("pandas", "numpy", "scipy", "matplotlib", "openpyxl", "pytest"):
        out.append(f"{m} {importlib.import_module(m).__version__}")
    return ", ".join(out)


def build_values(reports: Path, db: Path) -> dict[str, str]:
    d = load(reports)
    f = facts(d)
    e, m, b, lim = d["eda"], d["models"], d["backtest"], d["limits"]
    bank, n50 = e["assets"]["NSEBANK"], e["assets"]["NSEI"]
    g, rg = m["garch"], m["regimes"]
    ve = {(x["method"], x["conf"]): x for x in m["var_es"]}
    ev = {(x["method"], x["conf"]): x for x in b["evaluation"]}
    v: dict[str, str] = {}
    # --- headline
    v |= {"last": f["last"], "first": f["first"], "n": f"{f['n']:,}", "rec": f["rec"], "k": f"{f['k']:.2f}",
          "limit": P(f["limit"]), "cur": P(f["cur"]), "util": P(f["util"], 0), "status": f["status"],
          "warn": P(f["warn"], 0), "pctl": str(f["pctl"]), "pct_above": P(f["pct_above"], 1),
          "es_lim": P(f["es_lim"]), "k_exc1": str(f["k_exc1"]), "k_target": str(f["k_target"]),
          "fallback_sentence": ("No method passed every backtest rule; the recommendation is the least-bad model "
                                "plus a calibration add-on." if f["fallback"] else "")}
    # --- EDA
    v |= {"vol_b": P(bank["moments"]["ann_vol"], 1), "vol_n": P(n50["moments"]["ann_vol"], 1),
          "skew_b": f"{bank['moments']['skew']:.2f}", "kurt_b": f"{bank['moments']['excess_kurtosis']:.2f}",
          "kurt_ex": f"{bank['moments_ex_10sigma_outliers']['excess_kurtosis']:.2f}",
          "tdf": f"{bank['student_t_fit']['df']:.2f}", "mdd": P(bank["max_drawdown"], 1),
          "mdd_date": bank["max_drawdown_date"], "lb_r10": f"{bank['ljung_box_returns'][1]['Q']:.1f}",
          "lb_r2_10": f"{bank['ljung_box_squared'][1]['Q']:,.1f}", "beta": f"{e['relative']['beta']:.3f}",
          "corr": f"{e['relative']['correlation']:.3f}", "te": P(e["relative"]["tracking_error_ann"]),
          "min_r": P(bank["moments"]["min"]), "n_out": str(bank["n_10sigma_outliers"]),
          "repo_n": str(e["repo"]["n_changes_in_window"]), "repo_end": f"{e['repo']['rate_at_end']:.2f}\\%"}
    # --- models
    v |= {"g_mu": f"{g['mu']:.4f}", "g_omega": f"{g['omega']:.4f}", "g_alpha": f"{g['alpha']:.4f}",
          "g_beta": f"{g['beta']:.4f}", "g_nu": f"{g['nu']:.2f}", "g_pers": f"{g['persistence']:.4f}",
          "g_hl": f"{g['half_life_days']:.1f}", "g_uvol": P(g["uncond_vol_ann"], 1), "g_next": P(g["sigma_next_ann"], 1),
          "g_hl_check": f"{g['persistence'] ** g['half_life_days']:.3f}",
          "r_vol0": P(rg["vol_ann"][0], 1), "r_vol1": P(rg["vol_ann"][1], 1),
          "r_p00": f"{rg['P'][0][0]:.4f}", "r_p11": f"{rg['P'][1][1]:.4f}",
          "r_d0": f"{rg['expected_duration_days'][0]:.1f}", "r_d1": f"{rg['expected_duration_days'][1]:.1f}",
          "r_s1": P(rg["stationary_share"][1], 1), "r_next": P(rg["next_day_prob_high"], 1),
          "gv_var": f"{m['gaussian_vs_historical_99']['var_ratio']:.2f}",
          "gv_es": f"{m['gaussian_vs_historical_99']['es_ratio']:.2f}",
          "mc_sd": P(m["mc_noise_student_t_es99"]["sd_over_100_seeds"]),
          "seed": str(SEED), "paths": f"{N_MC_PATHS:,}"}
    rows = []
    for k in ("historical", "gaussian_mc", "student_t_mc", "garch_t", "ms_mixture"):
        a, c = ve[(k, 0.95)], ve[(k, 0.99)]
        rows.append(f"{METHOD_LABELS[k]} & {P(a['var_log'])} & {P(a['es_log'])} & {P(c['var_log'])} & {P(c['es_log'])} \\\\")
    v["var_table"] = "\n".join(rows)
    # --- backtest
    rows = []
    for k in ("historical", "gaussian_mc", "student_t_mc", "garch_t", "ms_mixture"):
        a, c = ev[(k, 0.95)], ev[(k, 0.99)]
        rows.append(f"{METHOD_LABELS[k]} & {a['exceptions']} & {a['kupiec_p']:.3f} & {c['exceptions']} & "
                    f"{c['kupiec_p']:.3f} & {c['zone_now']} ({int(c['exceptions_last250'])}) & "
                    f"{c['share_green'] * 100:.0f}\\% & {c['es_ratio']:.2f} \\\\")
    v |= {"bt_table": "\n".join(rows), "bt_n": f"{b['n_test_days']:,}", "bt_first": b["first_test_day"],
          "bt_last": b["last_test_day"], "bt_exp99": f"{0.01 * b['n_test_days']:.1f}",
          "bt_exp95": f"{0.05 * b['n_test_days']:.1f}", "window": str(WINDOW), "ms_refit": str(MS_REFIT_EVERY)}
    # --- worked examples computed by the project's own functions
    for x in (0, 5, 10):
        kp = kupiec_pof(x, 250, 0.01)
        v[f"kup_lr{x}"], v[f"kup_p{x}"] = f"{kp['LR']:.3f}", f"{kp['pvalue']:.4f}"
    gcf = gaussian_closed_form(0.0, 0.01, 0.99)
    tcf = student_t_closed_form(4.0, 0.0, 0.01, 0.99)
    v |= {"ex_gvar": P(gcf["var_log"], 3), "ex_ges": P(gcf["es_log"], 3),
          "ex_tvar": P(tcf["var_log"], 3), "ex_tes": P(tcf["es_log"], 3)}
    x5 = [1, 2, 3, 4, 5]
    v |= {"ex_acf1": f"{acf(x5, 1)[1]:.1f}", "ex_lbq": f"{ljung_box(x5, [1])['Q'].iloc[0]:.1f}"}
    v["ex_loss"] = P(1 - np.exp(-0.05), 3)
    v["ex_var_simple"] = P(1 - np.exp(-lim["current_calibrated_var_log"]))
    # --- reproducibility & exhibit
    v["ingest_rows"] = ingest_rows(db)
    v["versions"] = _tex_escape(versions())
    v |= exhibit_cells(reports / "Project1_Risk_Exhibit.xlsx")
    return v


def fill(template: str, values: dict[str, str]) -> str:
    keys = set(re.findall(r"<<([a-z0-9_]+)>>", template))
    missing = keys - values.keys()
    if missing:
        raise KeyError(f"template placeholders without values: {sorted(missing)}")
    unused = values.keys() - keys
    if unused:
        raise KeyError(f"values never used by the template: {sorted(unused)}")
    return re.sub(r"<<([a-z0-9_]+)>>", lambda mm: values[mm.group(1)], template)


def build(tex: Path) -> tuple[Path, str]:
    force_pandoc = os.environ.get("RISK1_FORCE_PANDOC") == "1"
    if shutil.which("pdflatex") and not force_pandoc:
        for _ in range(2):
            res = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex.name],
                                 cwd=tex.parent, capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError("pdflatex failed:\n" + res.stdout[-3000:])
        for ext in (".aux", ".log", ".out", ".toc"):
            tex.with_suffix(ext).unlink(missing_ok=True)
        return tex.with_suffix(".pdf"), "pdflatex"
    if shutil.which("pandoc"):
        # pandoc cannot draw TikZ: swap the diagram for its plain-text twin before converting.
        src = tex.read_text()
        src = re.sub(r"%TIKZ-START.*?%TIKZ-END", lambda _: r"\begin{verbatim}" + "\n" + TEXT_DIAGRAM + r"\end{verbatim}",
                     src, flags=re.S)
        tmp = tex.with_name(tex.stem + "_pandoc.tex")
        tmp.write_text(src)
        try:
            if shutil.which("wkhtmltopdf"):
                out = tex.with_name(tex.stem + "_pandoc.pdf")
                cmd = ["pandoc", tmp.name, "-s", "--toc", "--mathml", "--pdf-engine=wkhtmltopdf", "-o", out.name]
            else:
                out = tex.with_suffix(".html")
                cmd = ["pandoc", tmp.name, "-s", "--toc", "--mathml", "--embed-resources", "-o", out.name]
            res = subprocess.run(cmd, cwd=tex.parent, capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError("pandoc failed: " + res.stderr[-2000:])
        finally:
            tmp.unlink(missing_ok=True)
        return out, "pandoc"
    raise RuntimeError("neither pdflatex nor pandoc is installed; the .tex source was written but not built")


TEXT_DIAGRAM = """data/raw/*.xlsx  -->  data_pipeline  -->  data/risk.db (prices, returns, flags, gaps, repo)
                                              |
            +---------------------------------+------------------------------+
            v                                 v                              v
          eda.py                          models.py                     backtest.py
   (moments, ACF, drawdowns)    (VaR/ES x5, GARCH-t, regimes)   (500-day rolling, Kupiec,
            |                                 |                     traffic light, recommend)
            +----------------+----------------+------------------------------+
                             v                                               v
                         limits.py  -->  exhibit.py (xlsx) / memo.py (md, tex, pdf) / handbook.py
                                                     app/streamlit_app.py (dashboard)
"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", type=Path, default=REPORTS_DIR)
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    args = ap.parse_args(argv)
    needed = [args.db, args.reports / "Project1_Risk_Exhibit.xlsx", TEMPLATE]
    missing = [str(p) for p in needed if not p.exists()]
    if missing:
        print(f"ERROR: missing {missing}; run `make run` first.", file=sys.stderr)
        return 2
    try:
        values = build_values(args.reports, args.db)
        text = fill(TEMPLATE.read_text(), values)
    except (FileNotFoundError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    figdir = args.reports / "handbook_figures"
    figdir.mkdir(exist_ok=True)
    for src in ("eda/figures/fig4_distribution_qq.png", "eda/figures/fig5_acf.png", "models/figures/fig8_garch_vol.png",
                "models/figures/fig9_regimes.png", "backtest/figures/fig12_traffic_light.png",
                "models/figures/fig7_var_es_methods.png"):
        p = args.reports / src
        if not p.exists():
            print(f"ERROR: figure {p} missing; run `make run`.", file=sys.stderr)
            return 2
        shutil.copy(p, figdir / p.name)
    tex = args.reports / "project_handbook.tex"
    tex.write_text(text)
    try:
        out, engine = build(tex)
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 4
    print(f"OK: {tex} -> {out} ({engine})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
