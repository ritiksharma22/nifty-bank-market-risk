"""Trading-calendar analysis: find missing business days, classify them, fill only short data gaps.

Classification of a missing weekday (inside the observed date range):

* ``exchange_holiday``      - listed in a user-supplied NSE holiday file. Never filled.
* ``data_gap``              - holiday file supplied and the day is NOT a holiday, so the exchange
                              traded but the row is missing. Filled with the previous close only
                              if its run is <= MAX_FILL_GAP business days; filled rows get
                              ``is_filled = 1`` and are excluded from returns.
* ``unverified_nontrading`` - no holiday file, so we cannot tell a holiday from a gap. The day is
                              treated as a non-trading day and NOT filled (no silent forward-fill).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from risk1 import DataError
from risk1.config import MAX_FILL_GAP


def read_holidays(path: str | Path) -> pd.DatetimeIndex:
    """Read an optional NSE holiday list: CSV with a 'date' column (YYYY-MM-DD)."""
    path = Path(path)
    if not path.exists():
        raise DataError(f"Holiday file not found: {path}")
    df = pd.read_csv(path)
    if "date" not in df.columns:
        raise DataError(f"{path.name}: needs a 'date' column")
    return pd.DatetimeIndex(pd.to_datetime(df["date"], format="%Y-%m-%d")).normalize()


def build_gap_report(
    dates: pd.Series | pd.DatetimeIndex,
    holidays: pd.DatetimeIndex | None = None,
    max_fill: int = MAX_FILL_GAP,
) -> pd.DataFrame:
    """List every business day (Mon-Fri) between the first and last observation that has no row.

    Runs are counted in consecutive business days, so a Friday + Monday absence is one run of 2.
    Returns columns: date, run_id, run_length, classification, action.
    """
    idx = pd.DatetimeIndex(pd.to_datetime(dates)).normalize()
    if idx.empty:
        raise DataError("build_gap_report: no dates supplied")
    bdays = pd.bdate_range(idx.min(), idx.max())
    missing = bdays.difference(idx)
    cols = ["date", "run_id", "run_length", "classification", "action"]
    if missing.empty:
        return pd.DataFrame(columns=cols)

    pos = bdays.get_indexer(missing)
    run_id = np.concatenate([[0], np.cumsum(np.diff(pos) != 1)])
    rep = pd.DataFrame({"date": missing, "run_id": run_id})

    if holidays is None:
        rep["classification"] = "unverified_nontrading"
    else:
        rep["classification"] = np.where(rep["date"].isin(holidays), "exchange_holiday", "data_gap")

    # Run length is measured over the days of the same classification within a run.
    rep["run_key"] = rep["run_id"].astype(str) + "_" + rep["classification"]
    rep["run_length"] = rep.groupby("run_key")["date"].transform("size").astype(int)
    rep["action"] = "none"
    is_gap = rep["classification"] == "data_gap"
    rep.loc[is_gap & (rep["run_length"] <= max_fill), "action"] = "filled"
    rep.loc[is_gap & (rep["run_length"] > max_fill), "action"] = "not_filled_too_long"
    return rep[cols].reset_index(drop=True)


def apply_gap_fills(prices: pd.DataFrame, gaps: pd.DataFrame) -> pd.DataFrame:
    """Insert synthetic rows for gaps whose action is 'filled'.

    A filled row copies the previous real close into open/high/low/close, leaves volume and
    turnover empty, and sets ``is_filled = 1``. The input frame is not modified.
    """
    out = prices.copy()
    if "is_filled" not in out.columns:
        out["is_filled"] = 0
    to_fill = gaps.loc[gaps["action"] == "filled", "date"] if len(gaps) else pd.Series(dtype="datetime64[ns]")
    if len(to_fill) == 0:
        return out.sort_values("date").reset_index(drop=True)
    real = out.loc[out["is_filled"] == 0].sort_values("date")
    rows = []
    for d in pd.to_datetime(to_fill):
        prev = real.loc[real["date"] < d]
        if prev.empty:
            raise DataError(f"Cannot fill {d.date()}: no earlier observation")
        c = float(prev["close"].iloc[-1])
        rows.append({"date": d, "open": c, "high": c, "low": c, "close": c,
                     "volume": np.nan, "turnover_cr": np.nan, "is_filled": 1})
    out = pd.concat([out, pd.DataFrame(rows)], ignore_index=True)
    return out.sort_values("date").reset_index(drop=True)
