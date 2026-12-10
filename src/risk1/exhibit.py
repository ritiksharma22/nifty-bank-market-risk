"""Phase 5: one-sheet Excel exhibit with live formulas and a portfolio-value input cell.

Model outputs are written as blue input values (with their source file in column H); every
derived number (simple loss, INR amounts, Kupiec LR and p-value, traffic-light zone, limit,
utilisation, status) is an Excel formula, so changing the portfolio value or any input recalculates.

Usage: python -m risk1.exhibit [--out reports/Project1_Risk_Exhibit.xlsx]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from openpyxl import Workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation

from risk1.config import REPORTS_DIR
from risk1.models import METHOD_LABELS

F = "Arial"
BLUE, BLACK, GREY = "0000FF", "000000", "595959"
YELLOW = PatternFill("solid", fgColor="FFFF00")
HEAD = PatternFill("solid", fgColor="D9E1F2")
THIN = Border(bottom=Side(style="thin", color="BFBFBF"))
PCT = "0.00%;(0.00%);-"
INR = '"₹"#,##0;("₹"#,##0);-'
METHODS = ["historical", "gaussian_mc", "student_t_mc", "garch_t", "ms_mixture"]


def _font(color=BLACK, bold=False, size=10, italic=False):
    return Font(name=F, color=color, bold=bold, size=size, italic=italic)


def build(models: dict, back: dict, limits: dict, out: Path) -> Path:
    wb = Workbook()
    ws = wb.active
    ws.title = "Exhibit"
    ws.sheet_view.showGridLines = False
    for col, w in zip("ABCDEFGH", (42, 16, 14, 14, 14, 16, 16, 44)):
        ws.column_dimensions[col].width = w

    def put(cell, value, fmt=None, color=BLACK, bold=False, fill=None, italic=False, size=10):
        c = ws[cell]
        c.value = value
        c.font = _font(color, bold, size, italic)
        if fmt:
            c.number_format = fmt
        if fill:
            c.fill = fill
        return c

    def header(row, labels):
        for i, lab in enumerate(labels):
            c = put(f"{'ABCDEFGH'[i]}{row}", lab, bold=True, fill=HEAD)
            c.alignment = Alignment(horizontal="center" if i else "left", wrap_text=True)

    put("A1", "NIFTY Bank portfolio: one-day market risk exhibit", bold=True, size=14)
    put("A2", f"Data through {models['sample']['last']} (NSE index history; real data, not simulated). "
              "Risk-management input, not investment advice.", italic=True, color=GREY)
    put("A3", "Legend: blue = value copied from model outputs; black = formula; yellow = edit this cell.",
        italic=True, color=GREY)

    # ---- Inputs
    put("A5", "INPUTS", bold=True)
    put("A6", "Portfolio value (INR)")
    put("B6", 10_000_000, INR, BLUE, fill=YELLOW).comment = Comment(
        "Enter the portfolio's market value in rupees. Every INR figure below recalculates.", "Project 1")
    put("A7", "Backtest days (N)"); put("B7", back["n_test_days"], "#,##0", BLUE)
    put("A8", "VaR tail probability p (99%)"); put("B8", 0.01, "0.0%", BLUE)
    put("A9", "Kupiec significance level"); put("B9", 0.05, "0.0%", BLUE)
    put("H6", "Example value; change it.", italic=True, color=GREY)
    put("H7", "reports/backtest/summary.json", italic=True, color=GREY)

    # ---- Section A: next-day VaR / ES
    r0 = 11
    put(f"A{r0}", f"A. NEXT-DAY VaR AND ES (forecast for the trading day after {models['sample']['last']})", bold=True)
    header(r0 + 1, ["Method", "99% VaR (log)", "99% VaR (% value)", "99% ES (% value)", "95% VaR (% value)",
                    "99% VaR (INR)", "99% ES (INR)", "Source / note"])
    ve = {(d["method"], d["conf"]): d for d in models["var_es"]}
    for i, m in enumerate(METHODS):
        r = r0 + 2 + i
        d99, d95 = ve[(m, 0.99)], ve[(m, 0.95)]
        put(f"A{r}", METHOD_LABELS[m])
        put(f"B{r}", round(d99["var_log"], 6), PCT, BLUE)
        put(f"C{r}", f"=1-EXP(-B{r})", PCT)
        put(f"D{r}", round(d99["es_simple"], 6), PCT, BLUE)
        put(f"E{r}", round(d95["var_simple"], 6), PCT, BLUE)
        put(f"F{r}", f"=$B$6*C{r}", INR)
        put(f"G{r}", f"=$B$6*D{r}", INR)
        put(f"H{r}", "reports/models/summary.json" + (" (conditional)" if d99["type"] == "conditional" else ""),
            italic=True, color=GREY)
    ra_end = r0 + 1 + len(METHODS)
    put(f"A{ra_end + 1}", "Simple loss = 1 - exp(-log loss). ES (% value) is the tail mean of simple losses, "
                          "taken from the model output because it cannot be derived from log ES.", italic=True, color=GREY)

    # ---- Section B: backtest
    r1 = ra_end + 3
    put(f"A{r1}", "B. OUT-OF-SAMPLE BACKTEST, 99% VaR (rolling 500-day estimation)", bold=True)
    header(r1 + 1, ["Method", "Exceptions (x)", "Expected (N·p)", "Kupiec LR", "Kupiec p-value",
                    "Exceptions, last 250d", "Basel zone", "Kupiec result"])
    ev = {(d["method"], d["conf"]): d for d in back["evaluation"]}
    for i, m in enumerate(METHODS):
        r = r1 + 2 + i
        e = ev[(m, 0.99)]
        put(f"A{r}", METHOD_LABELS[m])
        put(f"B{r}", int(e["exceptions"]), "0", BLUE)
        put(f"C{r}", "=$B$7*$B$8", "0.0")
        lr = (f"=IF(B{r}=0,-2*$B$7*LN(1-$B$8),"
              f"-2*(($B$7-B{r})*LN(1-$B$8)+B{r}*LN($B$8))"
              f"+2*(($B$7-B{r})*LN(1-B{r}/$B$7)+B{r}*LN(B{r}/$B$7)))")
        put(f"D{r}", lr, "0.00")
        put(f"E{r}", f"=CHIDIST(D{r},1)", "0.000")
        put(f"F{r}", int(e["exceptions_last250"]), "0", BLUE)
        put(f"G{r}", f'=IF(F{r}<=4,"Green",IF(F{r}<=9,"Yellow","Red"))')
        put(f"H{r}", f'=IF(E{r}<$B$9,"Rejected at "&TEXT($B$9,"0%"),"Not rejected")')
    rb_end = r1 + 1 + len(METHODS)
    put(f"A{rb_end + 1}", "Kupiec LR = -2 ln[(1-p)^(N-x) p^x] + 2 ln[(1-x/N)^(N-x) (x/N)^x], chi-square with 1 df. "
                          "Basel zones on the last 250 days: Green 0-4, Yellow 5-9, Red 10+.", italic=True, color=GREY)

    # ---- Section C: limit
    r2 = rb_end + 3
    lim = limits
    method_label = METHOD_LABELS[lim["method"]]
    put(f"A{r2}", f"C. DAILY VaR LIMIT ({method_label}, 99%, one day)", bold=True)
    rows = [
        ("Calibration multiplier k", round(lim["calibration"]["k"], 2), "0.00", BLUE,
         f"Smallest k with backtest exceptions <= {lim['calibration']['target']} (was {lim['calibration']['exceptions_at_1']} at k=1)"),
        ("Current 99% VaR, log (latest 500-day window)", round(lim["current_var_log"], 6), PCT, BLUE,
         "reports/limits/summary.json"),
        ("ES / VaR ratio of current forecast", round(lim["es_to_var_ratio"], 4), "0.00", BLUE, "reports/limits/summary.json"),
        ("Calibrated VaR (% value)", "=1-EXP(-B{k}*B{v})", PCT, BLACK, "1 - exp(-k x VaR)"),
        ("Limit (% value)", lim["limit_simple"], PCT, BLUE,
         f"{lim['limit_rule']['percentile']}th pct of calibrated backtest VaR, rounded up to 0.25%"),
        ("Early-warning level", lim["limit_rule"]["warn_level"], "0%", BLUE, "Share of limit that triggers a warning"),
        ("Calibrated VaR (INR)", "=$B$6*B{cv}", INR, BLACK, ""),
        ("Limit (INR)", "=$B$6*B{lp}", INR, BLACK, ""),
        ("ES at the limit (INR)", "=B{li}*B{er}", INR, BLACK, "Limit x ES/VaR ratio"),
        ("Utilisation", "=B{cv}/B{lp}", "0.0%", BLACK, ""),
        ("Status", '=IF(B{ut}>=1,"BREACH",IF(B{ut}>=B{wl},"WARNING","OK"))', None, BLACK,
         "OK below warning; WARNING from warning level; BREACH at 100%"),
    ]
    idx = {}
    keys = ["k", "v", "er", "cv", "lp", "wl", "ci", "li", "ei", "ut", "st"]
    for j, key in enumerate(keys):
        idx[key] = r2 + 1 + j
    for j, (label, val, fmt, color, note) in enumerate(rows):
        r = r2 + 1 + j
        if isinstance(val, str):
            val = val.format(**idx)
        put(f"A{r}", label)
        c = put(f"B{r}", val, fmt, color, bold=label in ("Utilisation", "Status"))
        if note:
            put(f"C{r}", note, italic=True, color=GREY)
    end = r2 + len(rows)
    put(f"A{end + 2}", "Recommendation (rule-based, risk-management input, not investment advice): use "
        f"{method_label} 99% one-day VaR x k as the daily limit metric; escalate on WARNING; on BREACH reduce "
        "exposure or obtain approval; re-calibrate k when the Basel zone turns Yellow or Red.", italic=True)
    if lim.get("recommendation_fallback"):
        put(f"A{end + 3}", "Note: no method passed every backtest test; the chosen model is the least-bad and k is "
            "an in-sample add-on fitted on the same backtest.", italic=True, color=GREY)
    put(f"A{end + 5}", "Sources: NSE NIFTY Bank index history (user-supplied export); RBI policy-rate table "
        "(user-supplied). Generated by `make run`; numbers in blue are read from the pipeline outputs.",
        italic=True, color=GREY)

    dv = DataValidation(type="decimal", operator="greaterThanOrEqual", formula1="0",
                        showErrorMessage=True, error="Portfolio value must be a non-negative number.")
    ws.add_data_validation(dv)
    dv.add("B6")
    for row in ws.iter_rows(min_row=r0 + 2, max_row=rb_end):
        for c in row:
            if c.value is not None and c.row not in (r1, r1 + 1, ra_end + 1, ra_end + 2):
                c.border = THIN
    ws.freeze_panes = "A5"
    ws.print_options.gridLines = False
    ws.page_setup.orientation = "landscape"
    ws.page_setup.fitToWidth = 1
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", type=Path, default=REPORTS_DIR)
    ap.add_argument("--out", type=Path, default=REPORTS_DIR / "Project1_Risk_Exhibit.xlsx")
    args = ap.parse_args(argv)
    paths = [args.reports / "models" / "summary.json", args.reports / "backtest" / "summary.json",
             args.reports / "limits" / "summary.json"]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        print(f"ERROR: missing {missing}; run `make run` first.", file=sys.stderr)
        return 2
    m, b, lim = (json.loads(p.read_text()) for p in paths)
    print(f"OK: {build(m, b, lim, args.out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
