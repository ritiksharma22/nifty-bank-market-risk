"""Figures and Markdown report for the Phase 4 backtest (reads reports/backtest/*, never recomputes).

Usage: python -m risk1.backtest_report [--dir reports/backtest]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from risk1.backtest import METHODS, TL_BOUNDS, TL_DAYS  # noqa: E402
from risk1.config import REPORTS_DIR  # noqa: E402
from risk1.eda import GRID, INK, INK2, _finish, _style  # noqa: E402
from risk1.models import METHOD_LABELS  # noqa: E402

LOSS_C, VAR_C, EXC_C = "#9cc3ef", "#191919", "#f47230"
ZONE_FILL = {"green": "#e4f4e6", "yellow": "#fdf1d6", "red": "#fbe0e0"}   # light status tints (bands, labelled)


def figures(bt: pd.DataFrame, fig_dir: Path) -> list[Path]:
    _style()
    fig_dir.mkdir(parents=True, exist_ok=True)
    made = []
    # 1. Losses vs 99% VaR, one panel per method
    fig, axes = plt.subplots(len(METHODS), 1, figsize=(8, 9), sharex=True, sharey=True)
    for ax, m in zip(axes, METHODS):
        var = bt[f"{m}_var99"] * 100
        exc = bt.loss * 100 > var
        ax.plot(bt.index, bt.loss * 100, color=LOSS_C, linewidth=0.5)
        ax.plot(bt.index, var, color=VAR_C, linewidth=0.9)
        ax.scatter(bt.index[exc], bt.loss[exc] * 100, s=9, color=EXC_C, zorder=3)
        ax.set_title(f"{METHOD_LABELS[m]}: {int(exc.sum())} exceptions in {len(bt)} days "
                     f"(expected {0.01 * len(bt):.1f})", fontsize=9)
        ax.set_ylabel("Loss (%)")
        ax.set_ylim(-6, 20)
    axes[0].plot([], [], color=VAR_C, label="99% VaR forecast"); axes[0].plot([], [], color=LOSS_C, label="realised loss")
    axes[0].scatter([], [], color=EXC_C, s=9, label="exception"); axes[0].legend(loc="upper right", ncol=3, fontsize=7)
    p = fig_dir / "fig11_backtest_var99.png"
    _finish(fig, p, "Out-of-sample 99% VaR vs realised loss (500-day rolling estimation; y-axis clipped at 20%)")
    made.append(p)

    # 2. Rolling 250-day exception counts with Basel zones
    fig, axes = plt.subplots(len(METHODS), 1, figsize=(8, 8), sharex=True, sharey=True)
    g, y = TL_BOUNDS
    ymax = max(float((bt.loss > bt[f"{m}_var99"]).astype(int).rolling(TL_DAYS).sum().max()) for m in METHODS)
    for ax, m in zip(axes, METHODS):
        cnt = (bt.loss > bt[f"{m}_var99"]).astype(int).rolling(TL_DAYS).sum()
        ax.axhspan(-0.5, g + 0.5, color=ZONE_FILL["green"], zorder=0)
        ax.axhspan(g + 0.5, y + 0.5, color=ZONE_FILL["yellow"], zorder=0)
        ax.axhspan(y + 0.5, ymax + 5, color=ZONE_FILL["red"], zorder=0)
        ax.step(cnt.index, cnt, where="post", color=INK, linewidth=1)
        ax.set_title(METHOD_LABELS[m], fontsize=9); ax.set_ylabel("Exceptions")
        ax.set_ylim(-0.5, max(16.0, ymax + 1))
    for z, yy in (("Green 0-4", 2), ("Yellow 5-9", 7), ("Red 10+", 12)):
        axes[0].text(1.0, yy, z, transform=axes[0].get_yaxis_transform(), ha="right", va="center", fontsize=7, color=INK2)
    p = fig_dir / "fig12_traffic_light.png"
    _finish(fig, p, "Basel traffic light: 99% VaR exceptions in the trailing 250 days")
    made.append(p)
    return made


def write_report(summary: dict, out: Path, bt: pd.DataFrame) -> Path:
    ev = pd.DataFrame(summary["evaluation"])
    rec = summary["recommendation"]
    L = ["# Backtest report (Phase 4)", "",
         f"Generated {summary['generated_utc']}. Data status: {summary['data_status']}. "
         f"Out-of-sample days {summary['first_test_day']} to {summary['last_test_day']} ({summary['n_test_days']}); "
         f"each forecast is estimated on the previous {summary['window']} returns only. Markov-switching parameters "
         f"re-estimated every {summary['ms_refit_every']} days (filter updated daily). GARCH non-converged days: "
         f"{summary['garch_nonconverged_days']}.", "",
         "## Exceptions and Kupiec POF test", "",
         "| Method | Conf | Exceptions | Expected | Rate | Kupiec LR | p-value | ES ratio | Mean VaR |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for _, r in ev.iterrows():
        L.append(f"| {METHOD_LABELS[r.method]} | {r.conf:.0%} | {r.exceptions} | {r.expected:.1f} | {r.exception_rate:.2%} | "
                 f"{r.kupiec_LR:.2f} | {r.kupiec_p:.3f} | {r.es_ratio:.2f} | {r.mean_var:.2%} |")
    L += ["", "ES ratio = mean realised loss on exception days / mean forecast ES on those days (1 = ES well calibrated; "
          ">1 = ES too low).", "", "## Basel traffic light (99% VaR)", "",
          "| Method | Exceptions, last 250 days | Zone now | Kupiec p (last 250) | Green windows | Yellow | Red |",
          "|---|---:|---|---:|---:|---:|---:|"]
    for _, r in ev[ev.conf == 0.99].iterrows():
        L.append(f"| {METHOD_LABELS[r.method]} | {int(r.exceptions_last250)} | {r.zone_now} | {r.kupiec_p_last250:.3f} | "
                 f"{r.share_green:.1%} | {r.share_yellow:.1%} | {r.share_red:.1%} |")
    L += ["", "Window shares are over all overlapping 250-day windows in the test period.", "",
          "## 99% exceptions by calendar year", "",
          "| Year | Days | " + " | ".join(METHOD_LABELS[m] for m in METHODS) + " |",
          "|---|---:|" + "---:|" * len(METHODS)]
    yr = bt.index.year
    for y in sorted(set(yr)):
        b = bt[yr == y]
        L.append(f"| {y} | {len(b)} | " + " | ".join(str(int((b.loss > b[f'{m}_var99']).sum())) for m in METHODS) + " |")
    L += ["", "Expected per full year at 99%: about 2.5.", "",
          "## Method recommendation", "", f"**{METHOD_LABELS[rec['method']]}**"
          + (" (fallback: no method passed every rule)" if rec["fallback"] else "") + f". {rec['label']}", ""] + ([f"*{rec['note']}*", ""] if rec.get("note") else [])
    for step in rec["rules"]:
        if "dropped" in step:
            dropped = ", ".join(METHOD_LABELS[m] for m in step["dropped"]) or "none"
            L.append(f"- {step['rule']}: dropped {dropped}.")
        else:
            cands = ", ".join(METHOD_LABELS[m] for m in step.get("candidates", [])) or "-"
            L.append(f"- {step['rule']}: candidates {cands}; chosen {METHOD_LABELS[step['chosen']]}.")
    L += ["", "## Limits", "",
          f"- With p = 1% and {summary['n_test_days']} days only about {0.01 * summary['n_test_days']:.0f} exceptions are "
          "expected; over 250 days, 2.5. Kupiec has low power: a model can be materially wrong and still pass.",
          "- Kupiec tests the exception count only, not their clustering in time.",
          "- The test period contains one extreme crisis (2020); results depend heavily on it.", "",
          "## Figures", ""] + [f"![{f}](figures/{f})" for f in summary.get("figures", [])]
    p = out / "backtest_report.md"
    p.write_text("\n".join(L) + "\n")
    return p


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=REPORTS_DIR / "backtest")
    args = ap.parse_args(argv)
    sp, dp = args.dir / "summary.json", args.dir / "backtest_daily.csv"
    if not (sp.exists() and dp.exists()):
        print(f"ERROR: backtest outputs missing in {args.dir}; run `make backtest`.", file=sys.stderr)
        return 2
    summary = json.loads(sp.read_text())
    bt = pd.read_csv(dp, index_col="date", parse_dates=True)
    figs = figures(bt, args.dir / "figures")
    summary["figures"] = [f.name for f in figs]
    sp.write_text(json.dumps(summary, indent=2))
    print(f"OK: {write_report(summary, args.dir, bt)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
