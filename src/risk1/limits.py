"""Phase 5: turn the backtest into a daily VaR limit (a risk-management input, NOT investment advice).

Rule (fixed before looking at its output):
  1. Model: the method chosen by backtest.recommend() (99% one-day VaR).
  2. Calibration multiplier k: the smallest k >= 1 on a 0.01 grid such that, over the out-of-sample
     backtest, the number of days with loss > k * VaR_t does not exceed the expected count
     floor(0.01 * N). This is an empirical add-on for the model's measured under-coverage; it is
     fitted on the same backtest it corrects, so it is in-sample with respect to that period.
  3. Current calibrated VaR: k * VaR for the next trading day, estimated on the latest WINDOW returns
     (same set-up as the backtest, data through the last date only).
  4. Limit: the LIMIT_PCTL percentile of the calibrated daily VaR (simple loss) over the backtest,
     rounded UP to the next 0.25% of portfolio value, so the limit binds only in stressed periods.
  5. Utilisation = current calibrated VaR / limit; early warning at WARN_LEVEL, breach at 100%.
  6. Companion ES at the limit = limit * (ES / VaR) of the current forecast.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from risk1 import db as dbm
from risk1.backtest import WINDOW, forecast_window
from risk1.config import DEFAULT_DB, PORTFOLIO_SYMBOL, REPORTS_DIR
from risk1.regimes import fit_ms

LIMIT_PCTL = 90
ROUND_STEP = 0.0025
WARN_LEVEL = 0.80
K_GRID = np.round(np.arange(1.00, 3.001, 0.01), 2)
CONF = 0.99


def calibration_multiplier(loss: pd.Series, var: pd.Series, conf: float = CONF) -> dict:
    """Smallest k on K_GRID with #(loss > k*VaR) <= floor((1-conf) * N)."""
    if len(loss) != len(var) or len(loss) == 0:
        raise ValueError("loss and var must be non-empty and aligned")
    target = math.floor((1 - conf) * len(loss))
    for k in K_GRID:
        n = int((loss > k * var).sum())
        if n <= target:
            return {"k": float(k), "exceptions_at_k": n, "target": target,
                    "exceptions_at_1": int((loss > var).sum()), "n_days": int(len(loss))}
    raise ValueError(f"no k up to {K_GRID[-1]} brings exceptions to {target}")


def round_up(x: float, step: float = ROUND_STEP) -> float:
    """Round x up to the next multiple of step (with a tolerance for float noise)."""
    return math.ceil(x / step - 1e-9) * step


def compute_limit(bt: pd.DataFrame, method: str, r: pd.Series) -> dict:
    col = f"{method}_var99"
    es_col = f"{method}_es99"
    cal = calibration_multiplier(bt["loss"], bt[col])
    k = cal["k"]
    cal_var_simple = 1 - np.exp(-k * bt[col])
    limit = round_up(float(np.percentile(cal_var_simple, LIMIT_PCTL)))

    x = r.to_numpy()
    w = x[-WINDOW:]
    m = fit_ms(w)
    f = forecast_window(w, (m.mu, m.sigma, m.P, m.pi0))
    var_log, es_log = f[method][CONF]
    cur_simple = float(1 - np.exp(-k * var_log))
    util = cur_simple / limit
    return {
        "method": method, "conf": CONF, "calibration": cal,
        "limit_rule": {"percentile": LIMIT_PCTL, "round_step": ROUND_STEP, "warn_level": WARN_LEVEL},
        "limit_simple": limit,
        "share_backtest_days_above_limit": float((cal_var_simple > limit).mean()),
        "share_backtest_days_above_warning": float((cal_var_simple > WARN_LEVEL * limit).mean()),
        "forecast_for_day_after": str(r.index[-1].date()),
        "current_var_log": float(var_log), "current_es_log": float(es_log),
        "current_calibrated_var_log": float(k * var_log), "current_calibrated_var_simple": cur_simple,
        "es_to_var_ratio": float(es_log / var_log), "es_at_limit_simple": float(limit * es_log / var_log),
        "utilisation": float(util),
        "status": "BREACH" if util >= 1 else ("WARNING" if util >= WARN_LEVEL else "OK"),
        "label": "Risk-management input, not investment advice.",
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Project 1 VaR limit")
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    ap.add_argument("--backtest", type=Path, default=REPORTS_DIR / "backtest")
    ap.add_argument("--out", type=Path, default=REPORTS_DIR / "limits")
    args = ap.parse_args(argv)
    need = [args.db, args.backtest / "summary.json", args.backtest / "backtest_daily.csv"]
    missing = [str(p) for p in need if not p.exists()]
    if missing:
        print(f"ERROR: missing {missing}; run `make backtest` first.", file=sys.stderr)
        return 2
    bs = json.loads(need[1].read_text())
    bt = pd.read_csv(need[2], index_col="date", parse_dates=True)
    con = dbm.connect(args.db)
    try:
        r = dbm.load_returns(con, PORTFOLIO_SYMBOL)
    finally:
        con.close()
    if bt.index[-1] != r.index[-1]:
        print("ERROR: backtest is stale relative to the database; run `make backtest`.", file=sys.stderr)
        return 3
    try:
        res = compute_limit(bt, bs["recommendation"]["method"], r)
    except ValueError as exc:
        print(f"LIMIT ERROR: {exc}", file=sys.stderr)
        return 3
    res["generated_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    res["data_status"] = "real NSE data, not simulated"
    res["recommendation_fallback"] = bs["recommendation"]["fallback"]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(res, indent=2))
    print(f"OK: k={res['calibration']['k']:.2f}, limit={res['limit_simple']:.2%}, "
          f"utilisation={res['utilisation']:.0%} ({res['status']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
